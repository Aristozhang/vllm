#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare static K and adaptive DSD on a two-category mixture.

One server runs every ratio for a configuration. The adaptive arm uses the
batch-size schedule below and the default DynamicSD controller settings.

Example:
    /root/asdv2/.venv/bin/python benchmarks/asd/run_category_pair.py \
        --categories coding,translation --ignore-eos \
        --tag dsd_coding_translation

"""

import argparse
import json
import os
import random
import socket
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "results")
MODEL = "/root/autodl-fs/models/Llama-3.1-8B-Instruct"
DRAFT = "/root/autodl-fs/draft_models/zhuyksir-EAGLE3-Llama-3.1-8B-Instruct"
DATASET = "/root/zjvllm/datasets/spec_bench/question.jsonl"

RATIOS = (
    (1.0, "1:0"),
    (0.7, "0.7:0.3"),
    (0.5, "0.5:0.5"),
    (0.3, "0.3:0.7"),
    (0.0, "0:1"),
)


def dynamic_schedule(candidates: list[int], fallback_k: int) -> list[list]:
    return [
        [1, 64, candidates],
        [65, 128, [fallback_k]],
        [129, 512, [0]],
    ]


def log(message: str) -> None:
    print(f"[dsd-bench] {message}", flush=True)


def http_get(url: str, timeout: float = 5.0) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.read().decode()


def port_is_free(port: int) -> bool:
    sock = socket.socket()
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def wait_port_free(port: int, timeout: float = 120.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if port_is_free(port):
            return
        time.sleep(1)
    raise RuntimeError(f"port {port} is still in use")


def wait_health(port: int, proc: subprocess.Popen, log_path: str) -> None:
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with {proc.returncode}; see {log_path}")
        try:
            http_get(f"http://127.0.0.1:{port}/health", timeout=2)
            return
        except Exception:
            time.sleep(2)
    raise RuntimeError(f"server did not become healthy; see {log_path}")


def stop_server(proc: subprocess.Popen) -> None:
    import contextlib
    import signal

    def signal_group(sig: int) -> None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(os.getpgid(proc.pid), sig)

    signal_group(signal.SIGTERM)
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        signal_group(signal.SIGKILL)
        proc.wait(timeout=30)


def load_prompts(path: str, categories: tuple[str, str]) -> dict[str, list[str]]:
    pools: dict[str, list[str]] = {category: [] for category in categories}
    with open(path) as dataset:
        for line in dataset:
            row = json.loads(line)
            if row["category"] in pools:
                pools[row["category"]].append(row["turns"][0])
    missing = [category for category, rows in pools.items() if not rows]
    if missing:
        raise RuntimeError(f"missing categories {missing} in {path}")
    return pools


def make_plan(
    pools: dict[str, list[str]],
    num_prompts: int,
    high_ratio: float,
    categories: tuple[str, str],
) -> list[str]:
    high, low = categories
    num_high = int(num_prompts * high_ratio + 0.5)
    prompts = [pools[high][i % len(pools[high])] for i in range(num_high)]
    prompts += [pools[low][i % len(pools[low])] for i in range(num_prompts - num_high)]
    random.Random(0).shuffle(prompts)
    return prompts


def make_chat_renderer(model: str):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)

    def render(text: str) -> str:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            add_generation_prompt=True,
            tokenize=False,
        )

    return render


def snapshot_metrics(port: int) -> dict[str, float]:
    values: dict[str, float] = {}
    for line in http_get(f"http://127.0.0.1:{port}/metrics", timeout=10).splitlines():
        if not line or line.startswith("#"):
            continue
        key, _, value = line.rpartition(" ")
        name = key.split("{", 1)[0]
        if not name.startswith("vllm:spec_decode_"):
            continue
        try:
            values[key] = float(value)
        except ValueError:
            continue
    return values


def metric_sum(delta: dict[str, float], prefix: str) -> float:
    return sum(
        value
        for key, value in delta.items()
        if key == prefix or key.startswith(prefix + "{")
    )


def send_request(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    *,
    ignore_eos: bool,
) -> dict:
    started = time.perf_counter()
    response = requests.post(
        f"{base_url}/v1/completions",
        json={
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "seed": 0,
            "ignore_eos": ignore_eos,
        },
        timeout=600,
    )
    response.raise_for_status()
    payload = response.json()
    usage = payload.get("usage") or {}
    return {
        "latency": time.perf_counter() - started,
        "completion_tokens": int(usage.get("completion_tokens") or 0),
    }


def run_phase(
    *,
    base_url: str,
    port: int,
    model: str,
    label: str,
    prompts: list[str],
    max_tokens: int,
    concurrency: int,
    ignore_eos: bool,
) -> dict:
    before = snapshot_metrics(port)
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(
            pool.map(
                lambda prompt: send_request(
                    base_url, model, prompt, max_tokens, ignore_eos=ignore_eos
                ),
                prompts,
            )
        )
    elapsed = time.perf_counter() - started
    after = snapshot_metrics(port)
    delta = {
        key: after.get(key, 0.0) - before.get(key, 0.0)
        for key in set(before) | set(after)
    }

    total_tokens = sum(result["completion_tokens"] for result in results)
    drafts = metric_sum(delta, "vllm:spec_decode_num_drafts_total")
    draft_tokens = metric_sum(delta, "vllm:spec_decode_num_draft_tokens_total")
    accepted = metric_sum(delta, "vllm:spec_decode_num_accepted_tokens_total")
    avg_k = draft_tokens / drafts if drafts else float("nan")
    accept_len = 1.0 + accepted / drafts if drafts else float("nan")
    stats = {
        "ratio": label,
        "num_requests": len(results),
        "total_tokens": total_tokens,
        "elapsed_s": round(elapsed, 2),
        "throughput_tok_s": round(total_tokens / elapsed, 1),
        "accept_len": round(accept_len, 2),
        "accept_rate": round(accepted / draft_tokens, 4) if draft_tokens else None,
        "avg_k": round(avg_k, 2),
    }
    log(
        f"{label}: {stats['throughput_tok_s']:.1f} tok/s "
        f"acc={stats['accept_len']:.2f} avgK={stats['avg_k']:.2f}"
    )
    return stats


def spec_config(
    config: str,
    draft: str,
    candidates: list[int],
    fallback_k: int,
) -> dict:
    if config == "adaptive":
        return {
            "method": "eagle3",
            "model": draft,
            "num_speculative_tokens": max(candidates),
            "num_speculative_tokens_per_batch_size": dynamic_schedule(
                candidates, fallback_k
            ),
            "dynamic_speculative_decoding": {},
        }
    return {
        "method": "eagle3",
        "model": draft,
        "num_speculative_tokens": int(config.removeprefix("static")),
    }


def start_server(
    *,
    config: str,
    model: str,
    draft: str,
    port: int,
    log_path: str,
    max_model_len: int,
    gpu_memory_utilization: float,
    tensor_parallel_size: int,
    candidates: list[int],
    fallback_k: int,
) -> tuple[subprocess.Popen, dict]:
    spec = spec_config(config, draft, candidates, fallback_k)
    vllm = os.path.join(os.path.dirname(sys.executable), "vllm")
    command = [
        vllm,
        "serve",
        model,
        "--no-enable-prefix-caching",
        "--disable-log-requests",
        "--per-request-spec-decode-metrics",
        "summary",
        "--port",
        str(port),
        "--seed",
        "0",
        "--max-model-len",
        str(max_model_len),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--speculative-config",
        json.dumps(spec),
    ]
    if tensor_parallel_size > 1:
        command += ["--tensor-parallel-size", str(tensor_parallel_size)]

    env = dict(os.environ)
    env.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    log(f"start server: config={config} spec={json.dumps(spec)}")
    wait_port_free(port)
    with open(log_path, "w") as handle:
        proc = subprocess.Popen(
            command,
            stdout=handle,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
    wait_health(port, proc, log_path)
    return proc, spec


def summarize(phases: list[dict]) -> dict:
    total_tokens = sum(phase["total_tokens"] for phase in phases)
    elapsed = sum(phase["elapsed_s"] for phase in phases)
    return {
        "total_tokens": total_tokens,
        "elapsed_s": round(elapsed, 2),
        "throughput_tok_s": round(total_tokens / elapsed, 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="math_translation")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--requests", type=int, default=128)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--draft-model", default=DRAFT)
    parser.add_argument("--dataset", default=DATASET)
    parser.add_argument(
        "--categories",
        default="math,translation",
        help="Two spec_bench categories: high-acceptance, low-acceptance.",
    )
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument(
        "--configs",
        default="static3,static7,adaptive",
        help="Comma-separated arms such as static3,static5,adaptive.",
    )
    parser.add_argument(
        "--candidates",
        default="3,7",
        help="Adaptive candidates, e.g. 3,7 or 3,5.",
    )
    parser.add_argument(
        "--fallback-k",
        type=int,
        default=3,
        help="K for the second batch-size range.",
    )
    parser.add_argument(
        "--no-chat-template",
        action="store_true",
        help="Send raw completion prompts instead of the model chat template.",
    )
    parser.add_argument(
        "--ignore-eos",
        action="store_true",
        help="Generate exactly --max-tokens for every request.",
    )
    args = parser.parse_args()

    configs = [name.strip() for name in args.configs.split(",") if name.strip()]
    for config in configs:
        if config == "adaptive":
            continue
        if (
            not config.startswith("static")
            or not config.removeprefix("static").isdigit()
        ):
            parser.error(f"unknown config {config!r}")
    candidates = [int(value) for value in args.candidates.split(",") if value]
    if not candidates or any(k <= 0 for k in candidates):
        parser.error("--candidates must be positive integers")
    candidates = sorted(set(candidates))

    categories = tuple(name.strip() for name in args.categories.split(","))
    if len(categories) != 2 or categories[0] == categories[1]:
        parser.error("--categories must name two different categories")

    pools = load_prompts(args.dataset, categories)
    render = None if args.no_chat_template else make_chat_renderer(args.model)
    plans = []
    for ratio, label in RATIOS:
        prompts = make_plan(pools, args.requests, ratio, categories)
        if render is not None:
            prompts = [render(prompt) for prompt in prompts]
        plans.append((label, prompts))

    run_dir = os.path.join(RESULTS_DIR, args.tag)
    os.makedirs(run_dir, exist_ok=True)
    results = {}
    for config in configs:
        log_path = os.path.join(run_dir, f"server_{config}.log")
        proc, spec = start_server(
            config=config,
            model=args.model,
            draft=args.draft_model,
            port=args.port,
            log_path=log_path,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            tensor_parallel_size=args.tensor_parallel_size,
            candidates=candidates,
            fallback_k=args.fallback_k,
        )
        base_url = f"http://127.0.0.1:{args.port}"
        try:
            if args.warmup:
                warmup = plans[0][1][: args.warmup]
                log(f"warmup: {len(warmup)} requests")
                with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                    list(
                        pool.map(
                            lambda prompt, base_url=base_url: send_request(
                                base_url,
                                args.model,
                                prompt,
                                args.max_tokens,
                                ignore_eos=args.ignore_eos,
                            ),
                            warmup,
                        )
                    )
            phases = [
                run_phase(
                    base_url=base_url,
                    port=args.port,
                    model=args.model,
                    label=label,
                    prompts=prompts,
                    max_tokens=args.max_tokens,
                    concurrency=args.concurrency,
                    ignore_eos=args.ignore_eos,
                )
                for label, prompts in plans
            ]
        finally:
            stop_server(proc)
            wait_port_free(args.port)

        results[config] = {
            "config": config,
            "categories": categories,
            "ignore_eos": args.ignore_eos,
            "spec": spec,
            "phases": phases,
            "overall": summarize(phases),
        }
        with open(os.path.join(run_dir, f"phase_{config}.json"), "w") as output:
            json.dump(results[config], output, indent=2)

    print("\n" + "=" * 88)
    print(
        f"DSD {categories[0]}:{categories[1]}  requests/phase={args.requests}  "
        f"concurrency={args.concurrency}  max_tokens={args.max_tokens}"
    )
    print("=" * 88)
    print(f"{'ratio':<10}" + "".join(f"{name:>16}" for name in configs))
    print("-" * 88)
    for index, (label, _) in enumerate(plans):
        row = f"{label:<10}"
        for config in configs:
            phase = results[config]["phases"][index]
            row += f"{phase['throughput_tok_s']:>16.1f}"
        print(row)
    print("-" * 88)
    row = f"{'overall':<10}"
    for config in configs:
        row += f"{results[config]['overall']['throughput_tok_s']:>16.1f}"
    print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
