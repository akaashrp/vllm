# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from types import SimpleNamespace

from vllm.v1.engine import core


class _FakeNativeSimulator:

    init_kwargs = None

    def __init__(self, **kwargs):
        type(self).init_kwargs = kwargs
        self.stopped = False

    def run_simulation(self, snapshot, **kwargs):
        assert snapshot.inflight_batch is None
        assert kwargs == {
            "prompt_tokens": 123,
            "stop_mode": "prefill_done",
        }
        return {
            "estimated_wait_ms": 17.5,
            "num_batches": 3,
        }

    def stop(self):
        self.stopped = True


def test_queue_aligned_diagnostic_writes_native_prediction(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(
        core,
        "NativeSchedulerSimulationWorker",
        _FakeNativeSimulator,
    )
    scheduler_config = SimpleNamespace(
        simulation_batch_time_feature_set="legacy",
        simulation_intercept=0.1,
        simulation_prefill_coeff=0.2,
        simulation_prefill_sq_coeff=0.3,
        simulation_decode_coeff=0.4,
        simulation_sum_coeff=0.5,
        simulation_sum_sq_coeff=0.6,
        simulation_prefill_x_context_coeff=0.7,
    )
    output_path = tmp_path / "queue_aligned.jsonl"
    diagnostic = core._QueueAlignedTTFTDiagnostic(
        str(output_path),
        SimpleNamespace(scheduler_config=scheduler_config),
    )
    snapshot = SimpleNamespace(
        version=9,
        created_at=1234.5,
        build_latency_ms=0.125,
        requests={"existing": object()},
        inflight_batch=None,
    )

    diagnostic.submit(
        request_id="request-1",
        prompt_tokens=123,
        snapshot=snapshot,
    )
    diagnostic.close()

    record = json.loads(output_path.read_text(encoding="utf-8"))
    assert record["request_id"] == "request-1"
    assert record["status"] == "ok"
    assert record["estimated_ttft_ms"] == 17.5
    assert record["simulated_batches"] == 3
    assert record["snapshot_version"] == 9
    assert record["snapshot_num_requests"] == 1
    assert _FakeNativeSimulator.init_kwargs == {
        "interval_s": 0.0,
        "intercept": 0.1,
        "prefill_coeff": 0.2,
        "prefill_sq_coeff": 0.3,
        "decode_coeff": 0.4,
        "sum_coeff": 0.5,
        "sum_sq_coeff": 0.6,
    }


def test_engine_core_captures_diagnostic_state_before_admission():
    call_order = []
    snapshot = SimpleNamespace(
        build_latency_ms=0.0,
        inflight_batch=None,
    )

    class _FakeScheduler:

        def _build_state_snapshot(self, scheduler_output):
            assert scheduler_output is None
            call_order.append("snapshot")
            return snapshot

        def add_request(self, request):
            call_order.append("admit")

    class _FakeDiagnostic:

        def submit(self, **kwargs):
            call_order.append("simulate")
            assert kwargs == {
                "request_id": "request-1",
                "prompt_tokens": 123,
                "snapshot": snapshot,
            }

    engine_core = core.EngineCore.__new__(core.EngineCore)
    engine_core.scheduler = _FakeScheduler()
    engine_core._queue_aligned_ttft_diagnostic = _FakeDiagnostic()
    request = SimpleNamespace(
        request_id="request-1",
        pooling_params=None,
        kv_transfer_params=None,
        num_prompt_tokens=123,
    )

    engine_core.add_request(request)

    assert call_order == ["snapshot", "admit", "simulate"]
