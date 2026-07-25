# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from vllm.v1.engine import FinishReason
from vllm.v1.metrics.loggers import PerRequestWaitTimeLogger
from vllm.v1.metrics.stats import (
    FinishedRequestStats,
    IterationStats,
    RequestStateStats,
)


def test_iteration_stats_repr():
    iteration_stats = IterationStats()
    iteration_stats.iteration_timestamp = 0
    expected_repr = (
        "IterationStats("
        "iteration_timestamp=0, "
        "num_generation_tokens=0, "
        "num_prompt_tokens=0, "
        "num_preempted_reqs=0, "
        "finished_requests=[], "
        "max_num_generation_tokens_iter=[], "
        "n_params_iter=[], "
        "time_to_first_tokens_iter=[], "
        "inter_token_latencies_iter=[], "
        "waiting_lora_adapters={}, "
        "running_lora_adapters={})"
    )
    assert repr(iteration_stats) == expected_repr


def test_finished_request_preserves_first_token_latency():
    iteration_stats = IterationStats()
    iteration_stats.iteration_timestamp = 10.0
    request_stats = RequestStateStats(
        num_generation_tokens=2,
        arrival_time=1.0,
        queued_ts=2.0,
        scheduled_ts=3.0,
        first_token_ts=4.0,
        last_token_ts=5.0,
        first_token_latency=3.25,
    )

    iteration_stats.update_from_finished_request(
        FinishReason.STOP,
        num_prompt_tokens=16,
        max_tokens_param=8,
        req_stats=request_stats,
        request_id="request-1",
    )

    assert len(iteration_stats.finished_requests) == 1
    finished = iteration_stats.finished_requests[0]
    assert finished.first_token_latency == 3.25
    assert finished.queued_ts == 2.0
    assert finished.first_token_ts == 4.0


def test_per_request_logger_emits_exact_first_token_latency():
    class _Writer:
        def __init__(self) -> None:
            self.messages = []

        def enqueue(self, message):
            self.messages.append(message)

    logger = PerRequestWaitTimeLogger.__new__(PerRequestWaitTimeLogger)
    logger.model_name = "model"
    logger._file_writer = _Writer()
    iteration_stats = IterationStats()
    iteration_stats.finished_requests.append(
        FinishedRequestStats(
            finish_reason=FinishReason.STOP,
            request_id="request-1",
            first_token_latency=0.125,
            queued_ts=2.0,
            first_token_ts=4.0,
        )
    )

    logger.record(None, iteration_stats, engine_idx=2)

    assert len(logger._file_writer.messages) == 1
    assert "request_id=request-1" in logger._file_writer.messages[0]
    assert "ttft_s=0.125000" in logger._file_writer.messages[0]
    assert "queued_ts_s=2.000000000" in logger._file_writer.messages[0]
    assert "first_token_ts_s=4.000000000" in logger._file_writer.messages[0]
