# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.v1.core.sched.snapshot_serialization import (
    decode_scheduler_state_snapshot,
    encode_scheduler_state_snapshot,
    serialize_scheduler_state_snapshot,
)
from vllm.v1.core.sched.state_snapshot import (
    InflightBatchSnapshot,
    RequestStateSnapshot,
    SchedulerConfigSnapshot,
    SchedulerKVCacheSnapshot,
    SchedulerParallelSnapshot,
    SchedulerStateSnapshot,
)
from vllm.v1.kv_cache_interface import KVCacheGroupSpec, KVCacheSpec


def _build_snapshot() -> SchedulerStateSnapshot:
    req_snapshot = RequestStateSnapshot(
        request_id="req-1",
        status="RUNNING",
        priority=3,
        arrival_time=2.5,
        num_prompt_tokens=8,
        num_computed_tokens=4,
        num_output_target_tokens=16,
        num_prompt_processed_tokens=4,
        num_output_processed_tokens=2,
        max_tokens=64,
        num_preemptions=1,
        num_cached_tokens=4,
        is_long_prompt=True,
        kv_block_counts=(2, 1),
    )
    config_snapshot = SchedulerConfigSnapshot(
        max_num_batched_tokens=256,
        max_num_seqs=8,
        max_model_len=4096,
        long_prefill_token_threshold=512,
        chunked_prefill_enabled=False,
        policy="fcfs",
    )
    kv_cache_snapshot = SchedulerKVCacheSnapshot(
        num_gpu_blocks=4096,
        block_size=32,
        kv_cache_groups=[
            KVCacheGroupSpec(
                layer_names=["layer_a", "layer_b"],
                kv_cache_spec=KVCacheSpec(block_size=32),
            )
        ],
        kv_cache_usage=0.75,
        kv_cache_total_blocks=8192,
        kv_cache_free_blocks=1024,
    )
    parallel_snapshot = SchedulerParallelSnapshot(decode_context_parallel_size=2)
    return SchedulerStateSnapshot(
        version=7,
        created_at=123.45,
        num_running=1,
        num_waiting=0,
        running_request_ids=["req-1"],
        waiting_request_ids=[],
        requests={"req-1": req_snapshot},
        config=config_snapshot,
        kv_cache_config=kv_cache_snapshot,
        parallel_config=parallel_snapshot,
    )


def test_serialize_scheduler_state_snapshot_handles_nested_dataclasses():
    snapshot = _build_snapshot()
    serialized = serialize_scheduler_state_snapshot(snapshot)

    expected = {
        "version": 7,
        "created_at": 123.45,
        "num_running": 1,
        "num_waiting": 0,
        "running_request_ids": ["req-1"],
        "waiting_request_ids": [],
        "requests": {
            "req-1": {
                "request_id": "req-1",
                "status": "RUNNING",
                "priority": 3,
                "arrival_time": 2.5,
                "num_prompt_tokens": 8,
                "num_computed_tokens": 4,
                "num_output_target_tokens": 16,
                "num_prompt_processed_tokens": 4,
                "num_output_processed_tokens": 2,
                "max_tokens": 64,
                "num_preemptions": 1,
                "num_cached_tokens": 4,
                "is_long_prompt": True,
                "kv_block_counts": [2, 1],
            }
        },
        "config": {
            "max_num_batched_tokens": 256,
            "max_num_seqs": 8,
            "max_model_len": 4096,
            "long_prefill_token_threshold": 512,
            "chunked_prefill_enabled": False,
            "policy": "fcfs",
            "batch_time_feature_set": "legacy",
        },
        "kv_cache_config": {
            "num_gpu_blocks": 4096,
            "block_size": 32,
            "kv_cache_groups": [
                {
                    "layer_names": ["layer_a", "layer_b"],
                    "kv_cache_spec": {"block_size": 32},
                }
            ],
            "kv_cache_usage": 0.75,
            "kv_cache_total_blocks": 8192,
            "kv_cache_free_blocks": 1024,
        },
        "parallel_config": {"decode_context_parallel_size": 2},
        "resident_set_size": 0,
        "waiting_set_size": 0,
        "prefill_backlog_running_tokens": 0,
        "prefill_backlog_running_sq_sum_tokens": 0,
        "prefill_backlog_waiting_tokens": 0,
        "prefill_backlog_waiting_sq_sum_tokens": 0,
        "prefill_backlog_total_tokens": 0,
        "prefill_backlog_total_sq_sum_tokens": 0,
        "decode_backlog_total_tokens": 0,
        "running_context_length_sum_snapshot": 0,
        "running_context_length_sq_sum_snapshot": 0,
        "decode_reserve_tokens": 0,
        "inflight_batch": None,
        "build_latency_ms": 0.0,
    }
    assert serialized == expected


def test_inflight_batch_descriptor_round_trip():
    snapshot = _build_snapshot()
    snapshot.decode_reserve_tokens = 32
    snapshot.inflight_batch = InflightBatchSnapshot(
        batch_prefill_tokens=8,
        batch_prefill_tokens_sq=64,
        batch_decode_tokens=2,
        batch_total_context_len=24,
        batch_sq_sum_context_len=320,
        projected_output_request_indices=(0,),
        batch_prefill_x_processed_ctx_sum=96,
        scheduled_tokens_by_request={"req-1": 10},
    )

    decoded = decode_scheduler_state_snapshot(encode_scheduler_state_snapshot(snapshot))

    assert decoded["decode_reserve_tokens"] == 32
    assert decoded["inflight_batch"] == {
        "batch_prefill_tokens": 8,
        "batch_prefill_tokens_sq": 64,
        "batch_decode_tokens": 2,
        "batch_total_context_len": 24,
        "batch_sq_sum_context_len": 320,
        "projected_output_request_indices": [0],
        "batch_prefill_x_processed_ctx_sum": 96,
        "scheduled_tokens_by_request": {"req-1": 10},
    }
