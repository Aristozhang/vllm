#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measure static-K acceptance metrics for every spec_bench category."""

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "results")
MODEL = "/root/autodl-fs/models/Qwen3-4B"
DRAFT = "/root/autodl-fs/models/Qwen3-4B_eagle3"
DATASET = "/root/zjvllm/datasets/spec_bench/question.jsonl"


def log(message: str) -> None:
    print(f"[dsd-cat] {message}", flush=True)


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


def load_categories(path: str) -> dict[str, list[str]]:
    pools: dict[str, list[str]] = {}
    with open(path) as dataset:
        for line in dataset:
            row = json.loads(line)
            pools.setdefault(row["category"], []).append(row["turns"][0])
    return pools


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
        if not key.startswith("vllm:spec_decode_"):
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


def per_position_accept(delta: dict[str, float], num_positions: int) -> list[int]:
    accepted = [0] * num_positions
    pattern = re.compile(r'position="(\d+)"')
    for key, value in delta.items():
        if not key.startswith("vllm:spec_decode_num_accepted_tokens_per_pos_total{"):
            continue
        match = pattern.search(key)
        if match and int(match.group(1)) < num_positions:
            accepted[int(match.group(1))] += int(value)
    return accepted


def send_request(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    *,
    ignore_eos: bool,
) -> None:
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


def run_category(
    *,
    base_url: str,
    port: int,
    model: str,
    category: str,
    prompts: list[str],
    max_tokens: int,
    concurrency: int,
    ignore_eos: bool,
) -> dict:
    before = snapshot_metrics(port)
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        list(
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

    drafts = metric_sum(delta, "vllm:spec_decode_num_drafts_total")
    draft_tokens = metric_sum(delta, "vllm:spec_decode_num_draft_tokens_total")
    accepted = metric_sum(delta, "vllm:spec_decode_num_accepted_tokens_total")
    per_pos = per_position_accept(delta, 7)
    stats = {
        "category": category,
        "num_requests": len(prompts),
        "elapsed_s": round(elapsed, 2),
        "accept_len": round(1.0 + accepted / drafts, 3) if drafts else None,
        "draft_accept_rate": (
            round(accepted / draft_tokens, 4) if draft_tokens else None
        ),
        "per_position_accept": [
            round(value / drafts, 4) if drafts else None for value in per_pos
        ],
    }
    per_pos_pct = [
        round(value * 100, 1) if value is not None else None
        for value in stats["per_position_accept"]
    ]
    log(
        f"{category:<15} acc={stats['accept_len']:.2f} "
        f"rate={(stats['draft_accept_rate'] or 0) * 100:.1f}% "
        f"p={per_pos_pct}"
    )
    return stats


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="category_acceptance")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--requests-per-category", type=int, default=10)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--num-speculative-tokens", type=int, default=7)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--draft-model", default=DRAFT)
    parser.add_argument("--dataset", default=DATASET)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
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

    pools = load_categories(args.dataset)
    render = None if args.no_chat_template else make_chat_renderer(args.model)
    prompts_by_category = {
        category: [
            render(prompt) if render else prompt
            for prompt in pool[: args.requests_per_category]
        ]
        for category, pool in pools.items()
    }

    run_dir = os.path.join(RESULTS_DIR, args.tag)
    os.makedirs(run_dir, exist_ok=True)
    log_path = os.path.join(run_dir, "server_static7.log")
    spec = {
        "method": "eagle3",
        "model": args.draft_model,
        "num_speculative_tokens": args.num_speculative_tokens,
    }
    command = [
        os.path.join(os.path.dirname(sys.executable), "vllm"),
        "serve",
        args.model,
        "--no-enable-prefix-caching",
        "--disable-log-requests",
        "--per-request-spec-decode-metrics",
        "summary",
        "--port",
        str(args.port),
        "--seed",
        "0",
        "--max-model-len",
        str(args.max_model_len),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--speculative-config",
        json.dumps(spec),
    ]
    env = dict(os.environ)
    env.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    wait_port_free(args.port)
    log(f"start server: spec={json.dumps(spec)}")
    with open(log_path, "w") as handle:
        proc = subprocess.Popen(
            command,
            stdout=handle,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
    base_url = f"http://127.0.0.1:{args.port}"
    try:
        wait_health(args.port, proc, log_path)
        warmup = next(iter(prompts_by_category.values()))[:1]
        with ThreadPoolExecutor(max_workers=1) as pool:
            list(
                pool.map(
                    lambda prompt: send_request(
                        base_url,
                        args.model,
                        prompt,
                        args.max_tokens,
                        ignore_eos=args.ignore_eos,
                    ),
                    warmup,
                )
            )
        results = [
            run_category(
                base_url=base_url,
                port=args.port,
                model=args.model,
                category=category,
                prompts=prompts,
                max_tokens=args.max_tokens,
                concurrency=args.concurrency,
                ignore_eos=args.ignore_eos,
            )
            for category, prompts in prompts_by_category.items()
        ]
    finally:
        stop_server(proc)
        wait_port_free(args.port)

    payload = {
        "model": args.model,
        "draft_model": args.draft_model,
        "num_speculative_tokens": args.num_speculative_tokens,
        "requests_per_category": args.requests_per_category,
        "max_tokens": args.max_tokens,
        "ignore_eos": args.ignore_eos,
        "results": results,
    }
    with open(os.path.join(run_dir, "category_acceptance.json"), "w") as output:
        json.dump(payload, output, indent=2)

    print(
        "\n| category | accept_len | draft_rate | "
        + " | ".join(f"p{i}" for i in range(args.num_speculative_tokens))
        + " |"
    )
    print("|---|---:|---:|" + "---:|" * args.num_speculative_tokens)
    for row in results:
        per_pos = " | ".join(
            f"{value * 100:.1f}"
            for value in row["per_position_accept"]
            if value is not None
        )
        print(
            f"| {row['category']} | {row['accept_len']:.2f} | "
            f"{row['draft_accept_rate'] * 100:.1f}% | {per_pos} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
