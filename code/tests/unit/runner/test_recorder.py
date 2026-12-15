"""Recorder lifecycle, filtering, and immutable trace tests."""

import pytest

from helpers.contexts import make_episode_context, make_run_context
from helpers.mock_benchmark import MockBenchmark
from helpers.mock_policy import MockPolicy
from ovlab_benchmarks import BenchmarkActionRequest
from ovlab_core.contracts import EpisodeTerminalStatus, PredictionId, SignalAccess
from ovlab_runner import DeterministicClock, EpisodeRecorder, RecorderError, TraceRecordingPolicy


def test_recorder_builds_immutable_trace_and_filters_privileged_signals() -> None:
    episode = make_episode_context()
    benchmark, policy = MockBenchmark(maximum_steps=1), MockPolicy()
    benchmark.initialize(make_run_context())
    policy.initialize(make_run_context())
    policy.reset_episode(episode)
    reset = benchmark.reset_episode(episode)
    recorder = EpisodeRecorder(TraceRecordingPolicy(record_privileged_signals=False), DeterministicClock())
    recorder.start(episode)
    recorder.record_observation(reset.initial_observation, 0)
    recorder.record_signals(reset.evaluation_signals)
    prediction = policy.predict(reset.initial_observation)
    recorder.record_prediction(prediction)
    context = recorder.step_contexts[-1]
    result = benchmark.step(BenchmarkActionRequest(context, prediction.prediction_id, 0, prediction.actions[0], 2))
    recorder.record_step(context, result)
    trace = recorder.finalize(EpisodeTerminalStatus.SUCCESS)
    assert len(trace.executed_actions) == 1
    assert all(signal.access is not SignalAccess.PRIVILEGED for signal in trace.evaluation_signals)
    assert not trace.executed_actions[0].applied_action.flags.writeable
    with pytest.raises(RecorderError): recorder.finalize(EpisodeTerminalStatus.SUCCESS)


def test_recorder_rejects_duplicate_steps_and_unrecorded_prediction_relationship() -> None:
    episode = make_episode_context()
    benchmark = MockBenchmark()
    benchmark.initialize(make_run_context())
    reset = benchmark.reset_episode(episode)
    recorder = EpisodeRecorder(TraceRecordingPolicy(), DeterministicClock())
    recorder.start(episode)
    recorder.record_observation(reset.initial_observation, 0)
    with pytest.raises(RecorderError): recorder.record_observation(reset.initial_observation, 0)


def test_recorder_explicitly_audits_discarded_action_chunk_remainder() -> None:
    episode = make_episode_context()
    benchmark, policy = MockBenchmark(maximum_steps=1), MockPolicy(horizon=8)
    benchmark.initialize(make_run_context())
    policy.initialize(make_run_context())
    policy.reset_episode(episode)
    reset = benchmark.reset_episode(episode)
    recorder = EpisodeRecorder(TraceRecordingPolicy(), DeterministicClock())
    recorder.start(episode)
    recorder.record_observation(reset.initial_observation, 0)
    prediction = policy.predict(reset.initial_observation)
    recorder.record_prediction(prediction)
    context = recorder.step_contexts[-1]
    result = benchmark.step(BenchmarkActionRequest(context, prediction.prediction_id, 0, prediction.actions[0], 2))
    recorder.record_step(context, result)
    trace = recorder.finalize(EpisodeTerminalStatus.TIME_LIMIT)
    audit = trace.metadata["action_chunk_audit"][0]
    assert audit["generated_horizon"] == 8
    assert audit["executed_offsets"] == (0,)
    assert audit["discarded_unexecuted_offsets"] == tuple(range(1, 8))
    assert audit["executed_action_count"] == 1 and audit["discarded_action_count"] == 7


def test_duration_uses_only_runner_clock_with_simulation_and_utc_events():
    from dataclasses import replace
    from ovlab_runner.canonical_readers import episode_duration_ns

    episode = make_episode_context()
    benchmark = MockBenchmark()
    benchmark.initialize(make_run_context())
    reset = benchmark.reset_episode(episode)
    elapsed = 71_800_000_000
    utc = 1_790_000_000_000_000_000
    clock = DeterministicClock(start=10**15, increment=elapsed)
    recorder = EpisodeRecorder(TraceRecordingPolicy(), clock)
    legacy = {"episode_started_wall_time_utc_ns": utc, "episode_ended_wall_time_utc_ns": utc + elapsed}
    recorder.start(episode, legacy)
    recorder.record_observation(reset.initial_observation, 0)
    recorder.record_signals([replace(reset.evaluation_signals[0], timestamp_ns=utc + elapsed)])
    trace = recorder.finalize(EpisodeTerminalStatus.TIME_LIMIT)
    assert trace.start_timestamp_ns == 0 and trace.end_timestamp_ns == utc + elapsed
    assert trace.metadata["episode_duration_monotonic_ns"] == elapsed
    assert episode_duration_ns(trace.metadata) == episode_duration_ns(legacy) == elapsed
    assert episode_duration_ns(dict(legacy, episode_duration_monotonic_ns=7)) == 7
    assert episode_duration_ns(dict(legacy, episode_duration_monotonic_ns=False)) is None
    assert episode_duration_ns(dict(legacy, episode_ended_wall_time_utc_ns=utc - 1)) is None
    assert episode_duration_ns({}) is None
