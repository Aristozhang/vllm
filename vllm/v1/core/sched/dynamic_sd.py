# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Acceptance-length controller for adaptive Dynamic Speculative Decoding."""

import bisect
import math
from collections.abc import Sequence

from vllm.config.speculative import DynamicSDCandidates


class _AcceptLengthSlot:
    """One batch-size range of SGLang's deterministic acceptance-length policy."""

    def __init__(
        self,
        *,
        candidates: DynamicSDCandidates,
        initial_steps: int,
        ema_alpha: float,
        update_interval: int,
        warmup_batches: int,
        down_hysteresis: float,
        up_hysteresis: float,
        ceiling_coeff: float,
    ) -> None:
        self.candidates = candidates
        self.ema_alpha = ema_alpha
        self.update_interval = update_interval
        self.warmup_batches = warmup_batches
        self.down_hysteresis = down_hysteresis
        self.up_hysteresis = up_hysteresis
        self.ceiling_coeff = ceiling_coeff
        self.current_k = (
            initial_steps
            if initial_steps in candidates
            else candidates[len(candidates) // 2]
        )
        self.ema_accept_len = float(self.current_k - 1)
        self.batch_counter = 0

    def observe(self, batch_avg: float) -> tuple[bool, bool, bool]:
        """Update the EMA and maybe the step count.

        Returns ``(switched, sampled, decided)``. The EMA is updated during
        warmup too, matching SGLang; only the decision is gated.
        """
        sampled = self.current_k > 0
        if sampled:
            self.ema_accept_len = (
                1 - self.ema_alpha
            ) * self.ema_accept_len + self.ema_alpha * batch_avg
        self.batch_counter += 1
        if self.batch_counter <= self.warmup_batches:
            return False, sampled, False
        if (self.batch_counter - self.warmup_batches) % self.update_interval != 0:
            return False, sampled, False
        return self._recompute(), sampled, True

    def _recompute(self) -> bool:
        old_steps = self.current_k
        current_idx = self.candidates.index(old_steps)

        if old_steps == 0:
            current_idx = min(current_idx + 1, len(self.candidates) - 1)
            target = self.candidates[current_idx]
            if target > 0 and self.ema_accept_len < 0:
                self.ema_accept_len = float(target - 1)
            return self._apply(old_steps, target)

        old_idx = current_idx
        while current_idx > 0:
            prev_step = self.candidates[current_idx - 1]
            drop_threshold = (
                0.5 if prev_step == 0 else prev_step - 0.5
            ) + self.down_hysteresis
            if self.ema_accept_len <= drop_threshold:
                current_idx -= 1
            else:
                break

        if current_idx == old_idx:
            while current_idx < len(self.candidates) - 1:
                current_step = self.candidates[current_idx]
                rise_threshold = current_step - 0.5 + self.up_hysteresis
                if self.ema_accept_len > rise_threshold:
                    current_idx += 1
                else:
                    break

        target = self.candidates[current_idx]
        if self.ceiling_coeff > 0:
            ceiling = max(1, math.ceil(self.ema_accept_len * self.ceiling_coeff))
            if target > ceiling and target <= old_steps:
                while current_idx > 0 and self.candidates[current_idx] > ceiling:
                    current_idx -= 1
                target = self.candidates[current_idx]

        return self._apply(old_steps, target)

    def _apply(self, old_steps: int, target: int) -> bool:
        if target == old_steps:
            return False
        self.current_k = target
        return True


class DynamicSDController:
    """Choose K within each range's candidate list from accepted drafts."""

    def __init__(
        self,
        *,
        schedule: Sequence[tuple[int, int, int | DynamicSDCandidates]],
        initial_steps: int,
        ema_alpha: float = 0.2,
        update_interval: int = 5,
        warmup_batches: int = 10,
        down_hysteresis: float = -0.25,
        up_hysteresis: float = 0.0,
        ceiling_coeff: float = 0.0,
        accept_len_offset: float = 1.0,
    ) -> None:
        if initial_steps <= 0:
            raise ValueError("initial_steps must be > 0")
        if not 0.0 < ema_alpha <= 1.0:
            raise ValueError("ema_alpha must be in (0, 1]")
        if update_interval < 1:
            raise ValueError("update_interval must be >= 1")
        if warmup_batches < 0:
            raise ValueError("warmup_batches must be >= 0")
        if ceiling_coeff < 0:
            raise ValueError("ceiling_coeff must be >= 0")
        if accept_len_offset < 0:
            raise ValueError("accept_len_offset must be >= 0")
        if not schedule:
            raise ValueError("schedule must not be empty")

        self.schedule = []
        for range_start, range_end, value in schedule:
            candidates = (value,) if isinstance(value, int) else value
            self.schedule.append(
                (
                    range_start,
                    range_end,
                    tuple(sorted({min(initial_steps, k) for k in candidates})),
                )
            )
        if any(not candidates for _, _, candidates in self.schedule):
            raise ValueError("schedule candidate lists must not be empty")
        self._starts = [entry[0] for entry in self.schedule]
        self._slots = {
            bucket: _AcceptLengthSlot(
                candidates=candidates,
                initial_steps=initial_steps,
                ema_alpha=ema_alpha,
                update_interval=update_interval,
                warmup_batches=warmup_batches,
                down_hysteresis=down_hysteresis,
                up_hysteresis=up_hysteresis,
                ceiling_coeff=ceiling_coeff,
            )
            for bucket, (_, _, candidates) in enumerate(self.schedule)
            if len(candidates) > 1
        }
        self.accept_len_offset = accept_len_offset
        self.current_k = self._initial_k(initial_steps)

    def _initial_k(self, initial_steps: int) -> int:
        candidates = self.schedule[0][2]
        if len(candidates) <= 1:
            return candidates[0]
        return (
            initial_steps
            if initial_steps in candidates
            else candidates[len(candidates) // 2]
        )

    def _bucket(self, batch_size: int) -> int:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        return max(
            0,
            min(
                bisect.bisect_right(self._starts, batch_size) - 1,
                len(self.schedule) - 1,
            ),
        )

    def select_k(self, batch_size: int) -> int:
        """Return the K to propose for the next step."""
        if batch_size <= 0:
            return self.current_k
        bucket = self._bucket(batch_size)
        candidates = self.schedule[bucket][2]
        slot = self._slots.get(bucket)
        self.current_k = slot.current_k if slot is not None else candidates[0]
        return self.current_k

    def observe_step(
        self,
        *,
        batch_size: int,
        k_exec: int,
        num_decode_reqs: int,
        num_accepted: int,
    ) -> None:
        """Feed one executed step into the acceptance-length EMA."""
        if batch_size <= 0 or num_decode_reqs <= 0 or num_accepted < 0:
            return
        bucket = self._bucket(batch_size)
        slot = self._slots.get(bucket)
        if slot is None:
            return
        if k_exec <= 0:
            if slot.current_k == 0:
                slot.observe(0.0)
            return
        slot.observe(
            (num_accepted + self.accept_len_offset * num_decode_reqs) / num_decode_reqs
        )
