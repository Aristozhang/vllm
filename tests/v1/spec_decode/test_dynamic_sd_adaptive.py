# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for adaptive candidate lists in Dynamic SD schedules."""

import pytest

from vllm.config.speculative import (
    build_dynamic_sd_candidate_lookup,
    validate_and_normalize_dynamic_sd_schedule,
)
from vllm.v1.core.sched.dynamic_sd import DynamicSDController


def test_candidate_lookup_expands_lists_and_carries_gaps():
    lookup = build_dynamic_sd_candidate_lookup(
        [[1, 4, [3, 7]], [8, 16, [3]], [32, 64, [0]]],
        vllm_max_batch_size=40,
        vllm_num_speculative_tokens=7,
    )

    assert lookup[1] == (3, 7)
    assert lookup[4] == (3, 7)
    assert lookup[5] == (3, 7)
    assert lookup[8] == (3,)
    assert lookup[16] == (3,)
    assert lookup[17] == (3,)
    assert lookup[32] == (0,)
    assert lookup[40] == (0,)


def test_candidate_lookup_clamps_to_runtime_max():
    lookup = build_dynamic_sd_candidate_lookup(
        [[1, 8, [3, 7]]],
        vllm_max_batch_size=8,
        vllm_num_speculative_tokens=5,
    )

    assert lookup[1] == (3, 5)


def test_candidate_schedule_rejects_invalid_lists():
    with pytest.raises(ValueError, match="strictly ascending"):
        validate_and_normalize_dynamic_sd_schedule([(1, 8, [7, 3])])
    with pytest.raises(ValueError, match="must not be empty"):
        validate_and_normalize_dynamic_sd_schedule([(1, 8, [])])
    with pytest.raises(ValueError, match="must contain integers"):
        validate_and_normalize_dynamic_sd_schedule([(1, 8, [3, True])])


def test_controller_drops_and_recovers_k():
    controller = DynamicSDController(
        schedule=[(1, 64, (3, 7))],
        initial_steps=7,
        ema_alpha=1.0,
        update_interval=1,
        warmup_batches=0,
        down_hysteresis=-0.25,
        up_hysteresis=0.0,
        accept_len_offset=1.0,
    )

    assert controller.select_k(8) == 7

    # 1 accepted draft + the bonus token per request: 2.0.
    controller.observe_step(
        batch_size=8,
        k_exec=7,
        num_decode_reqs=8,
        num_accepted=8,
    )
    assert controller.select_k(8) == 3

    # 3 accepted drafts + the bonus token per request: 4.0.
    controller.observe_step(
        batch_size=8,
        k_exec=3,
        num_decode_reqs=8,
        num_accepted=24,
    )
    assert controller.select_k(8) == 7


def test_controller_uses_candidate_range_for_batch_size():
    controller = DynamicSDController(
        schedule=[(1, 8, (3, 7)), (9, 16, (3,))],
        initial_steps=7,
    )

    assert controller.select_k(8) == 7
    assert controller.select_k(9) == 3


def test_controller_clamps_candidates_to_runtime_max():
    controller = DynamicSDController(
        schedule=[(1, 64, (3, 7))],
        initial_steps=5,
        ema_alpha=1.0,
        update_interval=1,
        warmup_batches=0,
        down_hysteresis=-0.25,
        up_hysteresis=0.0,
        accept_len_offset=1.0,
    )

    assert controller.select_k(8) == 5
    controller.observe_step(
        batch_size=8,
        k_exec=5,
        num_decode_reqs=8,
        num_accepted=8,
    )
    assert controller.select_k(8) == 3
    controller.observe_step(
        batch_size=8,
        k_exec=3,
        num_decode_reqs=8,
        num_accepted=40,
    )
    assert controller.select_k(8) == 5


def test_controller_recovers_from_zero_k():
    controller = DynamicSDController(
        schedule=[(1, 64, (0, 3))],
        initial_steps=3,
        ema_alpha=1.0,
        update_interval=1,
        warmup_batches=0,
        down_hysteresis=-0.25,
        up_hysteresis=0.0,
        accept_len_offset=0.0,
    )

    assert controller.select_k(8) == 3
    controller.observe_step(
        batch_size=8,
        k_exec=3,
        num_decode_reqs=8,
        num_accepted=0,
    )
    assert controller.select_k(8) == 0
    controller.observe_step(
        batch_size=8,
        k_exec=0,
        num_decode_reqs=8,
        num_accepted=0,
    )
    assert controller.select_k(8) == 3
