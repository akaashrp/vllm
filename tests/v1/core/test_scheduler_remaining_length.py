# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Flag-gated survival-quantile remaining-length target (off / running_all / exhausted_only)."""

import json

import numpy as np
import pytest

from vllm.config import SchedulerConfig
from vllm.platforms.cpu import CpuPlatform
from vllm.v1.core.sched.remaining_length import (
    PROMPT_BIN_EDGES,
    RemainingLengthTable,
    prompt_bin,
    remaining_length_target,
    rule_name,
)
from vllm.v1.core.sched.snapshot_serialization import (
    encode_scheduler_state_snapshot,
    serialize_scheduler_state_snapshot,
)
from vllm.v1.request import OutputLengthPrediction, RequestStatus

from .utils import create_requests, create_scheduler

pytestmark = pytest.mark.cpu_test

BIN0 = [4, 6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32, 40, 48, 56, 60]
ALL = sorted(BIN0 + [5, 7, 9] + [3, 11, 13, 15, 17, 19, 21, 22, 23, 25, 26])


def _survival(values, generated, q):
    tail = np.array(values)[np.searchsorted(values, generated, side="right"):]
    return int(np.ceil(np.quantile(tail, q)))


@pytest.fixture(autouse=True)
def _force_cpu_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    import vllm.platforms

    monkeypatch.setattr(vllm.platforms, "_current_platform", CpuPlatform())


def _table(tmp_path, *, min_support=8, cap=64):
    path = tmp_path / "table.json"
    path.write_text(json.dumps({"schema_version": 1, "model": "m", "prompt_bin_edges": list(PROMPT_BIN_EDGES),
                                "min_support": min_support, "cap": cap,
                                "bins": {"0": BIN0, "1": [5, 7, 9], "all": ALL}}))
    return path


def test_prompt_bins_and_quantile_match_evaluate_tail(tmp_path):
    assert [prompt_bin(n) for n in (0, 127, 128, 511, 512, 2047, 2048, 8191, 8192, 32767, 32768)] == \
        [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5]
    table = RemainingLengthTable.load(_table(tmp_path))
    for generated in (0, 5, 11):
        for q in (0.5, 0.65, 0.8):
            assert table.survival_quantile(generated=generated, quantile=q, num_prompt_tokens=16) == \
                _survival(BIN0, generated, q)
            assert table.survival_quantile(generated=generated, quantile=q, num_prompt_tokens=16,
                                           conditioning="model") == _survival(ALL, generated, q)
    # bin 0 keeps only 7 survivors above 23 (< min_support 8): backed off to the model level
    assert table.survival_quantile(generated=23, quantile=0.5, num_prompt_tokens=16) == _survival(ALL, 23, 0.5)


def test_lookup_backs_off_and_reports_no_support(tmp_path):
    table = RemainingLengthTable.load(_table(tmp_path))
    # prompt bin 1 has 3 values (< min_support 8): back off to the model level.
    assert table.survival_quantile(generated=0, quantile=0.5, num_prompt_tokens=200) == _survival(ALL, 0, 0.5)
    # fewer than min_support survivors everywhere -> None
    assert table.survival_quantile(generated=40, quantile=0.5, num_prompt_tokens=16) is None
    assert table.unconditional_quantile(quantile=0.5, num_prompt_tokens=16) == _survival(BIN0, -1, 0.5) == 19
    assert table.sha256 is not None and len(table.sha256) == 64
    with pytest.raises(ValueError):
        table.survival_quantile(generated=0, quantile=0.5, num_prompt_tokens=16, conditioning="bucket")


def test_rule_names_and_modes():
    assert rule_name("off", 0.5, "prompt_bin") == "current"
    assert rule_name("running_all", 0.5, "prompt_bin") == "running_all_prompt_bin_q50"
    assert rule_name("exhausted_only", 0.65, "model") == "exhausted_only_model_q65"
    with pytest.raises(ValueError):
        rule_name("always", 0.5, "prompt_bin")
    for bad in (dict(remaining_length_mode="always"), dict(remaining_length_conditioning="bucket"),
                dict(remaining_length_quantile=1.5), dict(remaining_length_mode="running_all")):
        with pytest.raises(ValueError):
            SchedulerConfig(max_num_batched_tokens=64, max_num_seqs=4, max_model_len=64, **bad)


def test_target_modes_and_cap(tmp_path):
    table = RemainingLengthTable.load(_table(tmp_path))
    common = dict(quantile=0.5, conditioning="prompt_bin", num_prompt_tokens=16, max_target=64)
    inside = dict(current_target=20, num_output_processed_tokens=10)
    exhausted = dict(current_target=11, num_output_processed_tokens=10)
    q = _survival(BIN0, 10, 0.5)
    assert q > 11
    # off: always the current target
    assert remaining_length_target(table, mode="off", **common, **inside) == 20
    assert remaining_length_target(table, mode="off", **common, **exhausted) == 11
    # running_all: the survival quantile whether or not the current rule is exhausted
    assert remaining_length_target(table, mode="running_all", **common, **inside) == q
    assert remaining_length_target(table, mode="running_all", **common, **exhausted) == q
    # exhausted_only: unchanged inside the prediction, switches once <= 1 token remains
    assert remaining_length_target(table, mode="exhausted_only", **common, **inside) == 20
    assert remaining_length_target(table, mode="exhausted_only", **common, **exhausted) == q
    assert remaining_length_target(table, mode="exhausted_only", **common, current_target=10,
                                   num_output_processed_tokens=10) == q
    # model conditioning uses the model-level bin
    assert remaining_length_target(table, mode="running_all", quantile=0.5, conditioning="model",
                                   num_prompt_tokens=16, max_target=64, **exhausted) == _survival(ALL, 10, 0.5)
    # cap-aware: never above max_tokens / decode budget, never below generated + 1
    assert remaining_length_target(table, mode="running_all", quantile=0.5, conditioning="prompt_bin",
                                   num_prompt_tokens=16, max_target=12, **exhausted) == 12
    # no support left: keep the current target
    assert remaining_length_target(table, mode="running_all", **common, current_target=41,
                                   num_output_processed_tokens=40) == 41
    with pytest.raises(ValueError):
        remaining_length_target(table, mode="always", **common, **inside)


def _running_request(prediction, generated, max_tokens=64, prefill_done=True):
    request = create_requests(num_requests=1, num_tokens=16, max_tokens=max_tokens)[0]
    request.output_length_prediction = OutputLengthPrediction(mean_tokens=prediction)
    request.status = RequestStatus.RUNNING
    request.append_output_token_ids([1] * generated)
    request.num_computed_tokens = request.num_prompt_tokens + generated if prefill_done else 8
    return request


def _scheduler(tmp_path, mode=None, quantile=0.5, conditioning="prompt_bin"):
    scheduler = create_scheduler(enable_prefix_caching=False, max_model_len=256)
    if mode is not None:
        cfg = scheduler.vllm_config.scheduler_config
        cfg.remaining_length_mode = mode
        cfg.remaining_length_table = str(_table(tmp_path))
        cfg.remaining_length_quantile = quantile
        cfg.remaining_length_conditioning = conditioning
        scheduler.__init__(scheduler.vllm_config, scheduler.kv_cache_config, scheduler.structured_output_manager)
    return scheduler


def test_scheduler_target_off_path_unchanged_and_modes(tmp_path):
    off = _scheduler(tmp_path)
    assert off._remaining_length_table is None and off._remaining_length_mode == "off"
    running_all = _scheduler(tmp_path, "running_all")
    exhausted_only = _scheduler(tmp_path, "exhausted_only", quantile=0.65)
    reserve = 4.0
    target = lambda s, r: s._snapshot_output_target(r, snapshot_base_reserve_tokens=reserve)
    inside = _running_request(16.0, 10)          # prediction 16 + reserve 4 = 20 > 10 + 1
    exhausted = _running_request(16.0, 22)       # 20 <= 22 + 1: current rule floors at 23
    assert target(off, inside) == 20 and target(off, exhausted) == 23
    assert target(exhausted_only, inside) == 20
    # bin 0 has 7 survivors above 22, so the lookup backs off to the model level
    assert target(exhausted_only, exhausted) == _survival(ALL, 22, 0.65) > 23
    assert target(running_all, inside) == _survival(BIN0, 10, 0.5) != 20
    assert target(running_all, exhausted) == _survival(ALL, 22, 0.5)
    # the request cap binds
    assert target(running_all, _running_request(16.0, 22, max_tokens=24)) == 24
    # waiting requests and running prefills never switch
    waiting = _running_request(16.0, 22)
    waiting.status = RequestStatus.WAITING
    assert target(running_all, waiting) == target(exhausted_only, waiting) == 23
    prefill = _running_request(16.0, 0, prefill_done=False)
    assert target(running_all, prefill) == target(off, prefill) == 20


def test_provenance_present_only_when_flag_on(tmp_path):
    off = _scheduler(tmp_path)
    serialized = serialize_scheduler_state_snapshot(off._build_state_snapshot())
    assert not any(key.startswith("remaining_length") for key in serialized["config"])
    on = _scheduler(tmp_path, "running_all", quantile=0.5, conditioning="prompt_bin")
    serialized = serialize_scheduler_state_snapshot(on._build_state_snapshot())
    assert serialized["config"]["remaining_length_rule"] == "running_all_prompt_bin_q50"
    assert serialized["config"]["remaining_length_quantile"] == 0.5
    assert serialized["config"]["remaining_length_table_sha256"] == on._remaining_length_table.sha256
    assert b"remaining_length_rule" in encode_scheduler_state_snapshot(on._build_state_snapshot())
