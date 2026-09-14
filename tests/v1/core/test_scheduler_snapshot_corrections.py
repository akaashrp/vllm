# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Mapping

import pytest

from vllm.platforms.cpu import CpuPlatform
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.sched.state_snapshot import SchedulerStateSnapshot
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput
from vllm.v1.request import OutputLengthPrediction, Request, RequestStatus

from .utils import EOS_TOKEN_ID, create_requests, create_scheduler

pytestmark = pytest.mark.cpu_test

_PUBLISH_INTERVAL_S = 3600.0
_NORMAL_TOKEN_ID = 1000


@pytest.fixture(autouse=True)
def _force_cpu_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    import vllm.platforms

    monkeypatch.setattr(vllm.platforms, "_current_platform", CpuPlatform())


def _create_scheduler(
    *,
    max_num_batched_tokens: int = 64,
    max_num_seqs: int = 16,
    num_speculative_tokens: int | None = None,
) -> Scheduler:
    return create_scheduler(
        enable_prefix_caching=False,
        max_num_batched_tokens=max_num_batched_tokens,
        max_num_seqs=max_num_seqs,
        max_model_len=256,
        num_speculative_tokens=num_speculative_tokens,
    )


def _create_requests(
    *,
    num_requests: int,
    num_tokens: int = 8,
    max_tokens: int = 64,
    predicted_output_tokens: float = 16.0,
) -> list[Request]:
    requests = create_requests(
        num_requests=num_requests,
        num_tokens=num_tokens,
        max_tokens=max_tokens,
    )
    for request in requests:
        request.output_length_prediction = OutputLengthPrediction(
            mean_tokens=predicted_output_tokens
        )
    return requests


def _enable_snapshots(scheduler: Scheduler) -> list[SchedulerStateSnapshot]:
    snapshots: list[SchedulerStateSnapshot] = []
    scheduler.set_snapshot_consumer(
        snapshots.append,
        interval_s=_PUBLISH_INTERVAL_S,
    )
    return snapshots


def _model_output(
    scheduler_output: SchedulerOutput,
    sampled_tokens: Mapping[str, list[int]],
) -> ModelRunnerOutput:
    request_ids = list(scheduler_output.num_scheduled_tokens)
    assert set(request_ids) == set(sampled_tokens)
    return ModelRunnerOutput(
        req_ids=request_ids,
        req_id_to_index={
            request_id: index for index, request_id in enumerate(request_ids)
        },
        sampled_token_ids=[
            list(sampled_tokens[request_id]) for request_id in request_ids
        ],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


def _assert_committed_after(
    planned: SchedulerStateSnapshot,
    committed: SchedulerStateSnapshot,
) -> None:
    assert committed.version == planned.version + 1
    assert committed.created_at >= planned.created_at
    assert committed.inflight_batch is None


def test_partial_prefill_projection_matches_empty_model_output() -> None:
    scheduler = _create_scheduler(max_num_batched_tokens=4, max_num_seqs=1)
    request = _create_requests(num_requests=1)[0]
    scheduler.add_request(request)
    snapshots = _enable_snapshots(scheduler)

    scheduler_output = scheduler.schedule()

    assert scheduler_output.num_scheduled_tokens == {request.request_id: 4}
    assert len(snapshots) == 1
    planned = snapshots[0]
    assert planned.inflight_batch is not None
    assert planned.inflight_batch.batch_prefill_tokens == 4
    assert planned.inflight_batch.batch_prefill_tokens_sq == 16
    assert planned.inflight_batch.batch_decode_tokens == 0
    assert planned.inflight_batch.projected_output_request_indices == ()
    assert planned.inflight_batch.scheduled_tokens_by_request == {
        request.request_id: 4
    }

    scheduler.update_from_output(
        scheduler_output,
        _model_output(scheduler_output, {request.request_id: []}),
    )

    assert len(snapshots) == 1
    assert request.num_output_tokens == 0
    assert request.request_id in scheduler.requests


def test_later_prefill_chunk_snapshot_carries_processed_context_cross_term() -> None:
    scheduler = _create_scheduler(max_num_batched_tokens=4, max_num_seqs=1)
    request = _create_requests(num_requests=1)[0]
    scheduler.add_request(request)
    snapshots: list[SchedulerStateSnapshot] = []
    scheduler.set_snapshot_consumer(snapshots.append, interval_s=0.0)

    first_output = scheduler.schedule()
    assert first_output.batch_prefill_x_processed_ctx_sum == 0
    scheduler.update_from_output(
        first_output,
        _model_output(first_output, {request.request_id: []}),
    )

    second_output = scheduler.schedule()

    assert second_output.batch_prefill_tokens == 4
    assert second_output.batch_prefill_x_processed_ctx_sum == 16
    assert snapshots[-1].inflight_batch is not None
    assert snapshots[-1].inflight_batch.batch_prefill_x_processed_ctx_sum == 16


def test_matching_mixed_batch_needs_no_committed_correction() -> None:
    scheduler = _create_scheduler()
    decode_request, prefill_request = _create_requests(num_requests=2)

    scheduler.add_request(decode_request)
    first_output = scheduler.schedule()
    scheduler.update_from_output(
        first_output,
        _model_output(first_output, {decode_request.request_id: [_NORMAL_TOKEN_ID]}),
    )

    scheduler.add_request(prefill_request)
    snapshots = _enable_snapshots(scheduler)
    scheduler_output = scheduler.schedule()

    assert len(snapshots) == 1
    planned = snapshots[0]
    assert planned.running_request_ids == [
        decode_request.request_id,
        prefill_request.request_id,
    ]
    assert planned.inflight_batch is not None
    assert planned.inflight_batch.batch_prefill_tokens == 8
    assert planned.inflight_batch.batch_prefill_tokens_sq == 64
    assert planned.inflight_batch.batch_decode_tokens == 1
    assert planned.inflight_batch.batch_total_context_len == 17
    assert planned.inflight_batch.batch_sq_sum_context_len == 145
    assert planned.inflight_batch.projected_output_request_indices == (0, 1)

    scheduler.update_from_output(
        scheduler_output,
        _model_output(
            scheduler_output,
            {
                decode_request.request_id: [_NORMAL_TOKEN_ID + 1],
                prefill_request.request_id: [_NORMAL_TOKEN_ID + 2],
            },
        ),
    )

    assert len(snapshots) == 1
    assert decode_request.num_output_tokens == 2
    assert prefill_request.num_output_tokens == 1


def test_early_eos_emits_committed_snapshot_while_engine_remains_busy() -> None:
    scheduler = _create_scheduler()
    stopped_request, running_request = _create_requests(num_requests=2)
    scheduler.add_request(stopped_request)
    scheduler.add_request(running_request)
    snapshots = _enable_snapshots(scheduler)

    scheduler_output = scheduler.schedule()
    planned = snapshots[0]
    assert planned.requests[stopped_request.request_id].num_output_target_tokens > 1

    scheduler.update_from_output(
        scheduler_output,
        _model_output(
            scheduler_output,
            {
                stopped_request.request_id: [EOS_TOKEN_ID],
                running_request.request_id: [_NORMAL_TOKEN_ID],
            },
        ),
    )

    assert len(snapshots) == 2
    _assert_committed_after(planned, snapshots[1])
    committed = snapshots[1]
    assert stopped_request.request_id not in committed.requests
    assert committed.running_request_ids == [running_request.request_id]
    assert (
        committed.requests[
            running_request.request_id
        ].num_output_processed_tokens
        == 1
    )
    assert scheduler.get_num_unfinished_requests() == 1


def test_unexpected_output_count_emits_committed_snapshot() -> None:
    scheduler = _create_scheduler()
    divergent_request, matching_request = _create_requests(num_requests=2)
    scheduler.add_request(divergent_request)
    scheduler.add_request(matching_request)
    snapshots = _enable_snapshots(scheduler)

    scheduler_output = scheduler.schedule()
    planned = snapshots[0]
    assert planned.inflight_batch is not None
    assert planned.inflight_batch.projected_output_request_indices == (0, 1)

    scheduler.update_from_output(
        scheduler_output,
        _model_output(
            scheduler_output,
            {
                divergent_request.request_id: [
                    _NORMAL_TOKEN_ID,
                    _NORMAL_TOKEN_ID + 1,
                ],
                matching_request.request_id: [_NORMAL_TOKEN_ID + 2],
            },
        ),
    )

    assert len(snapshots) == 2
    _assert_committed_after(planned, snapshots[1])
    committed = snapshots[1]
    assert (
        committed.requests[divergent_request.request_id].num_output_processed_tokens
        == 2
    )
    assert (
        committed.requests[
            matching_request.request_id
        ].num_output_processed_tokens
        == 1
    )


def test_projected_finish_that_continues_emits_committed_snapshot() -> None:
    scheduler = _create_scheduler()
    request = _create_requests(
        num_requests=1,
        max_tokens=64,
        predicted_output_tokens=1.0,
    )[0]
    scheduler.add_request(request)

    # The production reserve is 32 tokens before residual history warms up.
    # Advance to one token before that projected target without snapshot work.
    for token_offset in range(32):
        scheduler_output = scheduler.schedule()
        scheduler.update_from_output(
            scheduler_output,
            _model_output(
                scheduler_output,
                {request.request_id: [_NORMAL_TOKEN_ID + token_offset]},
            ),
        )

    assert request.num_output_tokens == 32
    snapshots = _enable_snapshots(scheduler)
    scheduler_output = scheduler.schedule()
    planned = snapshots[0]
    assert planned.requests[request.request_id].num_output_target_tokens == 33
    assert planned.inflight_batch is not None
    assert planned.inflight_batch.projected_output_request_indices == (0,)

    scheduler.update_from_output(
        scheduler_output,
        _model_output(
            scheduler_output,
            {request.request_id: [_NORMAL_TOKEN_ID + 32]},
        ),
    )

    assert len(snapshots) == 2
    _assert_committed_after(planned, snapshots[1])
    committed = snapshots[1]
    assert request.request_id in committed.requests
    assert committed.requests[request.request_id].num_output_processed_tokens == 33
    assert not request.is_finished()


def test_aborted_request_during_execution_emits_committed_snapshot() -> None:
    scheduler = _create_scheduler()
    aborted_request, running_request = _create_requests(num_requests=2)
    scheduler.add_request(aborted_request)
    scheduler.add_request(running_request)
    snapshots = _enable_snapshots(scheduler)

    scheduler_output = scheduler.schedule()
    planned = snapshots[0]
    scheduler.finish_requests(
        aborted_request.request_id,
        RequestStatus.FINISHED_ABORTED,
    )

    scheduler.update_from_output(
        scheduler_output,
        _model_output(
            scheduler_output,
            {
                aborted_request.request_id: [_NORMAL_TOKEN_ID],
                running_request.request_id: [_NORMAL_TOKEN_ID + 1],
            },
        ),
    )

    assert len(snapshots) == 2
    _assert_committed_after(planned, snapshots[1])
    committed = snapshots[1]
    assert aborted_request.request_id not in committed.requests
    assert committed.running_request_ids == [running_request.request_id]
    assert scheduler.get_num_unfinished_requests() == 1


def test_speculative_rejection_emits_committed_snapshot() -> None:
    scheduler = _create_scheduler(num_speculative_tokens=2)
    request = _create_requests(num_requests=1)[0]
    scheduler.add_request(request)

    first_output = scheduler.schedule()
    scheduler.update_from_output(
        first_output,
        _model_output(first_output, {request.request_id: [_NORMAL_TOKEN_ID]}),
    )
    scheduler.update_draft_token_ids(
        DraftTokenIds(
            req_ids=[request.request_id],
            draft_token_ids=[
                [_NORMAL_TOKEN_ID + 1, _NORMAL_TOKEN_ID + 2],
            ],
        )
    )

    snapshots = _enable_snapshots(scheduler)
    scheduler_output = scheduler.schedule()
    planned = snapshots[0]
    assert scheduler_output.scheduled_spec_decode_tokens == {
        request.request_id: [_NORMAL_TOKEN_ID + 1, _NORMAL_TOKEN_ID + 2]
    }

    # Returning only the bonus token means both draft tokens were rejected.
    scheduler.update_from_output(
        scheduler_output,
        _model_output(
            scheduler_output,
            {request.request_id: [_NORMAL_TOKEN_ID + 3]},
        ),
    )

    assert len(snapshots) == 2
    _assert_committed_after(planned, snapshots[1])
    committed = snapshots[1]
    assert committed.requests[request.request_id].num_output_processed_tokens == 2
    assert request.num_computed_tokens == request.num_tokens - 1


def test_idle_engine_commits_even_when_finish_matches_projection() -> None:
    scheduler = _create_scheduler()
    request = _create_requests(
        num_requests=1,
        max_tokens=1,
        predicted_output_tokens=1.0,
    )[0]
    scheduler.add_request(request)
    snapshots = _enable_snapshots(scheduler)

    scheduler_output = scheduler.schedule()
    planned = snapshots[0]
    assert planned.requests[request.request_id].num_output_target_tokens == 1
    assert planned.inflight_batch is not None
    assert planned.inflight_batch.projected_output_request_indices == (0,)

    scheduler.update_from_output(
        scheduler_output,
        _model_output(scheduler_output, {request.request_id: [_NORMAL_TOKEN_ID]}),
    )

    assert request.status == RequestStatus.FINISHED_LENGTH_CAPPED
    assert len(snapshots) == 2
    _assert_committed_after(planned, snapshots[1])
    committed = snapshots[1]
    assert committed.num_running == 0
    assert committed.num_waiting == 0
    assert committed.requests == {}
