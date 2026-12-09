"""Concrete LIBERO adapter lifecycle tests over the fake native boundary."""

from dataclasses import replace

import numpy as np
import pytest

from helpers.contexts import make_run_context, make_step_context
from helpers.fake_libero import FakeLiberoBackend, fake_libero_episode
from ovlab_benchmarks import BenchmarkActionRequest, BenchmarkLifecycleError
from ovlab_libero import (
    LiberoAdapterSettings,
    LiberoBenchmarkAdapter,
    LiberoConfigurationError,
    LiberoDependencyError,
    LiberoEnvironmentError,
)
from ovlab_libero import tasks as libero_tasks
from ovlab_core.contracts import PredictionId


def request(context, index=0, action=None):
    return BenchmarkActionRequest(
        make_step_context(context, index, 10 + index),
        PredictionId(f"prediction-{index}"),
        0,
        np.zeros(7, dtype=np.float32) if action is None else action,
        10 + index,
    )


def adapter(*, backend=None, **settings):
    defaults = {"camera_width": 5, "camera_height": 4, "initialization_settling_steps": 0}
    defaults.update(settings)
    return LiberoBenchmarkAdapter(LiberoAdapterSettings(**defaults), backend=backend or FakeLiberoBackend())


def test_reset_metadata_state_and_instruction_mapping() -> None:
    backend = FakeLiberoBackend(state_count=3)
    benchmark = adapter(backend=backend)
    benchmark.initialize(make_run_context())
    reset = benchmark.reset_episode(fake_libero_episode(rollout_index=5))
    assert reset.metadata["initial_state_index"] == 2
    assert reset.metadata["settling_steps"] == 0
    assert reset.initial_observation.instruction.text == "perform native task 0"
    np.testing.assert_array_equal(backend.environments[0].selected_state, [2])
    observation_names = {image.name for image in reset.initial_observation.images}
    assert not observation_names & {value.name for value in reset.evaluation_signals}


@pytest.mark.skipif(not hasattr(libero_tasks, "initial_state_id"), reason="selected LIBERO revision predates reset identity")
def test_reset_identity_binds_state_catalog_and_reset_settings() -> None:
    class ModifiedCatalog(FakeLiberoBackend):
        def discover_suite(self, suite_name):
            first, *others = super().discover_suite(suite_name)
            return (replace(first, initial_states=(*first.initial_states[:-1], np.array([42.0]))), *others)

    def reset_id(*, rollout_index=0, **options):
        benchmark = adapter(**options)
        benchmark.initialize(make_run_context())
        try:
            return benchmark.reset_episode(fake_libero_episode(rollout_index=rollout_index)).metadata["initial_state_id"]
        finally:
            benchmark.close()

    baseline = reset_id()
    assert baseline.startswith("libero-reset-sha256:")
    assert baseline == reset_id()
    assert baseline != reset_id(rollout_index=1)
    assert baseline != reset_id(initialization_settling_steps=1)
    assert baseline != reset_id(base_seed=1)
    assert baseline != reset_id(backend=ModifiedCatalog())


def test_reset_rejects_non_authoritative_instruction() -> None:
    benchmark = adapter()
    benchmark.initialize(make_run_context())
    with pytest.raises(LiberoConfigurationError, match="authoritative"):
        benchmark.reset_episode(fake_libero_episode(instruction="different"))


def test_settling_steps_use_verified_open_gripper_noop() -> None:
    backend = FakeLiberoBackend()
    benchmark = adapter(backend=backend, initialization_settling_steps=2)
    benchmark.initialize(make_run_context())
    benchmark.reset_episode(fake_libero_episode())
    assert len(backend.environments[0].actions) == 2
    np.testing.assert_array_equal(backend.environments[0].actions[0], [0, 0, 0, 0, 0, 0, -1])


def test_requested_and_applied_action_are_preserved() -> None:
    benchmark = adapter()
    context = fake_libero_episode()
    benchmark.initialize(make_run_context())
    benchmark.reset_episode(context)
    action = np.array([0.1, 0, 0, 0, 0, 0, -1], dtype=np.float32)
    result = benchmark.step(request(context, action=action))
    np.testing.assert_array_equal(result.executed_action.requested_action, action)
    np.testing.assert_array_equal(result.executed_action.applied_action, action)


def test_success_terminates_and_releases_environment() -> None:
    backend = FakeLiberoBackend(success_after=1)
    benchmark = adapter(backend=backend)
    context = fake_libero_episode()
    benchmark.initialize(make_run_context())
    benchmark.reset_episode(context)
    result = benchmark.step(request(context))
    assert result.terminated and not result.truncated and result.success is True
    assert result.next_observation is not None
    assert str(result.next_observation.step_id).endswith("-step-1")
    assert backend.environments[0].closed
    with pytest.raises(BenchmarkLifecycleError):
        benchmark.step(request(context, 1))


def test_time_limit_truncates_without_fabricating_success() -> None:
    backend = FakeLiberoBackend()
    benchmark = adapter(backend=backend, maximum_episode_steps=1)
    context = fake_libero_episode()
    benchmark.initialize(make_run_context())
    benchmark.reset_episode(context)
    result = benchmark.step(request(context))
    assert result.truncated and not result.terminated and result.success is False
    assert result.next_observation is not None
    assert str(result.next_observation.step_id).endswith("-step-1")
    assert backend.environments[0].closed


def test_simulator_state_is_recorded_as_privileged_audit_only_signal() -> None:
    backend = FakeLiberoBackend()
    benchmark = adapter(backend=backend, maximum_episode_steps=1)
    context = fake_libero_episode()
    capabilities = benchmark.initialize(make_run_context())
    reset = benchmark.reset_episode(context)
    result = benchmark.step(request(context))
    spec = capabilities.signal_registry.resolve("simulator.state")
    assert spec.access.value == "privileged" and spec.optional is True
    reset_state = next(signal for signal in reset.evaluation_signals if signal.name == "simulator.state")
    final_state = next(signal for signal in result.evaluation_signals if signal.name == "simulator.state")
    assert reset_state.access.value == "privileged"
    assert final_state.access.value == "privileged"
    assert reset_state.value.shape == final_state.value.shape == spec.shape


def test_reward_does_not_infer_authoritative_success() -> None:
    backend = FakeLiberoBackend()
    benchmark = adapter(backend=backend, maximum_episode_steps=2)
    context = fake_libero_episode()
    benchmark.initialize(make_run_context())
    benchmark.reset_episode(context)
    native = backend.environments[0]

    def reward_only_step(action):
        native.actions.append(np.asarray(action).copy())
        native.steps += 1
        return native.raw, 1.0, False, {}

    native.step = reward_only_step
    result = benchmark.step(request(context))
    signals = {signal.name: signal.value for signal in result.evaluation_signals}
    assert result.reward == 1.0
    assert signals["benchmark.reward"] == 1.0
    assert result.success is False
    assert signals["benchmark.task_success"] is False


def test_native_step_error_can_be_aborted_without_leaking_environment() -> None:
    backend = FakeLiberoBackend()
    benchmark = adapter(backend=backend)
    context = fake_libero_episode()
    benchmark.initialize(make_run_context())
    benchmark.reset_episode(context)
    native = backend.environments[0]

    def failing_step(action):
        del action
        raise RuntimeError("native step failure")

    native.step = failing_step
    with pytest.raises(LiberoEnvironmentError, match="native LIBERO step failed"):
        benchmark.step(request(context))
    benchmark.abort_episode()
    assert native.closed


def test_close_releases_environment_and_is_idempotent() -> None:
    backend = FakeLiberoBackend()
    benchmark = adapter(backend=backend)
    benchmark.initialize(make_run_context())
    benchmark.reset_episode(fake_libero_episode())
    benchmark.close()
    benchmark.close()
    assert backend.environments[0].closed


def test_step_before_reset_fails() -> None:
    benchmark = adapter()
    context = fake_libero_episode()
    benchmark.initialize(make_run_context())
    with pytest.raises(BenchmarkLifecycleError):
        benchmark.step(request(context))


def test_default_backend_reports_missing_dependency_clearly() -> None:
    with pytest.raises(LiberoDependencyError):
        LiberoBenchmarkAdapter().initialize(make_run_context())
