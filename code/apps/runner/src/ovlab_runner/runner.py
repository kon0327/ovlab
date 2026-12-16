"""In-process synchronous ExperimentRunner."""

from collections import Counter
from itertools import groupby
import warnings

from ovlab_core.contracts import EpisodeTrace, OVLAB_VERSION
from ovlab_core.progress import ConsoleProgress
from ovlab_metrics import (
    MetricEvaluator, MetricRegistry, MetricStatus, TaskMetricPlugin, aggregate_episode_results,
)

from .canonical_readers import digest, plain
from .connection import connect_components
from .configuration import RunConfigurationSnapshot
from .errors import ArtifactError, ConnectionError, ExperimentExecutionError, RunnerError, RunnerLifecycleError
from .execution import execute_episode
from .lifecycle import RunnerState, SystemClock
from .plan import EpisodeErrorPolicy
from .provenance import StaticProvenanceProvider
from .rollouts import RolloutUnit, plan_rollout_units


class ExperimentRunner:
    version = OVLAB_VERSION

    def __init__(self, plan, benchmark, policy, artifact_store, *, metric_registry=None, clock=None, provenance_provider=None, configuration_snapshot=None, postprocessor=None, postprocessor_failure_policy="warn"):
        self.plan = plan
        self.benchmark = benchmark
        self.policy = policy
        self.store = artifact_store
        self.metric_registry = metric_registry if metric_registry is not None else MetricRegistry()
        self.clock = clock or SystemClock()
        self.provenance_provider = provenance_provider or StaticProvenanceProvider()
        if configuration_snapshot is not None and not isinstance(configuration_snapshot, RunConfigurationSnapshot):
            raise TypeError("configuration_snapshot must be a RunConfigurationSnapshot or None")
        self.configuration_snapshot = configuration_snapshot
        if postprocessor_failure_policy != "warn":
            raise ValueError("postprocessor_failure_policy must be warn")
        self.postprocessor = postprocessor
        self.postprocessor_failure_policy = postprocessor_failure_policy
        self.state = RunnerState.CREATED
        self.connection_report = None
        self._resources_closed = False

    def _connect_components(self):
        self._require(RunnerState.CREATED)
        try:
            report = connect_components(self.plan, self.benchmark, self.policy, self.metric_registry)
        except Exception as exc:
            self.state = RunnerState.FAILED
            self._close_resources()
            raise ConnectionError(f"runner connection failed: {exc}") from exc
        self.connection_report = report
        return report

    def connect(self):
        return self._connect()

    def _connect(self, *, rollout_units=None, recorded_report=None):
        if recorded_report is None:
            report = self._connect_components()
            if rollout_units is not None and digest(self._rollout_identity(report)) != rollout_units["runtime_identity_sha256"]:
                raise ArtifactError("assembler runtime identity differs from rollout workers")
        else:
            report = recorded_report
            if (report.plan_hash != self.plan.hash or not report.compatibility_report.compatible
                    or tuple(task.task_id for task in report.selected_tasks) != self.plan.selected_task_ids):
                raise ArtifactError("recorded connection differs from the assembly plan")
            self.connection_report = report
        started = {
            "run_id": str(self.plan.run_context.run_id), "plan_hash": self.plan.hash,
            "contract_version": self.plan.run_context.contract_version, "runner_version": self.version,
            "benchmark": {"name": report.benchmark_name, "version": report.benchmark_version},
            "policy": {"name": report.policy_name, "version": report.policy_version},
            "metrics": [{"id": item.metric_id, "version": item.metric_version} for item in report.enabled_metric_descriptors],
            "recording_policy_hash": self.plan.trace_recording_policy.hash,
            "start_wall_time_utc_ns": self.clock.wall_time_utc_ns(),
            "provenance": self.provenance_provider.collect().as_dict(), "metadata": dict(self.plan.metadata),
        }
        if self.configuration_snapshot is not None:
            started["scientific_config_hash"] = self.configuration_snapshot.scientific_config_hash
            started["execution_config_hash"] = self.configuration_snapshot.execution_config_hash
        if rollout_units is not None:
            started["rollout_units"] = rollout_units
        runtime = self._component_runtime()
        if runtime:
            started["assembly_runtime" if rollout_units is not None else "runtime"] = runtime
        try:
            self.store.create_run(self.plan.run_context.run_id, started)
            if self.configuration_snapshot is not None:
                self.store.write_configuration(self.plan.run_context.run_id, self.configuration_snapshot)
            self.store.write_plan(self.plan.run_context.run_id, self.plan)
            self.store.write_connection_report(self.plan.run_context.run_id, report)
        except Exception as exc:
            self.state = RunnerState.FAILED
            self._close_resources()
            raise ConnectionError("runner artifact initialization failed") from exc
        self.state = RunnerState.CONNECTED
        return report

    def run_unit(self, unit: RolloutUnit, *, unit_store=None) -> tuple[EpisodeTrace, ...]:
        """Run one unit from CREATED and return raw traces for separate staging.

        Units are complete only when every episode returns a benchmark outcome.
        The ordinary run artifact store is reserved for whole-run publication.
        """
        self._require(RunnerState.CREATED)
        if not isinstance(unit, RolloutUnit):
            raise RunnerError("run_unit requires a RolloutUnit")
        unit.validate(self.plan)
        try:
            if unit_store is not None:
                completed = unit_store.read(unit)
                if completed is not None:
                    self.state = RunnerState.COMPLETED
                    return completed
            report = self._connect_components()
            self.state = RunnerState.RUNNING
            worker_identity = self._rollout_identity(report) if unit_store is not None else None
            traces = []
            task = report.selected_tasks[unit.task_order_index]
            for rollout_index in range(unit.start_index, unit.stop_index):
                trace, error = execute_episode(
                    self.plan, task, unit.task_order_index, rollout_index,
                    self.benchmark, self.policy, self.clock,
                )
                if isinstance(error, KeyboardInterrupt):
                    raise error
                if error is not None:
                    raise ExperimentExecutionError(f"episode failed in rollout unit {unit.unit_id}") from error
                traces.append(trace)
            completed = tuple(traces)
            if unit_store is not None:
                # The assembler can run on a different device from the rollout workers.
                runtime = self._component_runtime()
                runtime["connection_metadata"] = plain(report.metadata)
                caps = plain(report.metadata.get("policy_capabilities", {}))
                provider = caps.get("provider_identity")
                details = caps.get("runtime") or (provider.get("runtime") if isinstance(provider, dict) else None)
                if isinstance(details, dict):
                    runtime["policy_runtime"] = details
                completed = unit_store.publish(unit, traces, runtime=runtime, runtime_identity=worker_identity)
            self.state = RunnerState.COMPLETED
            return completed
        except BaseException as exc:
            self.state = RunnerState.ABORTED if isinstance(exc, KeyboardInterrupt) else RunnerState.FAILED
            raise
        finally:
            self._close_resources()

    def run(self):
        return self._run()

    def run_from_units(self, unit_store, *, block_size: int, connection_from_evidence=None):
        """Publish the canonical evaluation from a complete, verified unit set."""
        self._require(RunnerState.CREATED)
        units = plan_rollout_units(self.plan, block_size=block_size)
        evidence = [unit_store.evidence(unit) for unit in units]
        missing = [unit.unit_id for unit, record in zip(units, evidence) if record is None]
        if missing:
            raise ArtifactError(f"cannot assemble evaluation: {len(missing)} rollout units missing (first: {missing[0]})")
        identity = evidence[0]["runtime_identity"]
        identities = {digest(record.pop("runtime_identity")) for record in evidence}
        if len(identities) != 1:
            raise ArtifactError("cannot assemble rollout units from different runtime identities")
        runtimes, unit_records = {}, []
        for record in evidence:
            runtime = record.pop("runtime")
            runtime_id = digest(runtime)
            runtimes[runtime_id] = runtime
            unit_records.append({**record, "runtime_sha256": runtime_id})
        rollout_units = {"execution_sha256": unit_store.execution_sha256, "units": unit_records, "runtimes": runtimes}
        rollout_units["runtime_identity_sha256"] = identities.pop()
        recorded_report = None
        if connection_from_evidence is not None:
            if self.policy is not None or self.benchmark is not None:
                raise ArtifactError("offline assembly cannot replace a live runtime identity")
            recorded_report = connection_from_evidence(identity, tuple(runtimes.values()))
            rollout_units["assembly"] = "offline"
        pinned = ((unit, record["manifest_sha256"]) for unit, record in zip(units, unit_records, strict=True))
        groups = {index: tuple(group) for index, group in groupby(pinned, key=lambda item: item[0].task_order_index)}
        store, postprocessor = self.store, self.postprocessor
        try:
            with store.stage_completed_run(self.plan.run_context.run_id) as stage:
                self.store, self.postprocessor = stage, None
                self._connect(rollout_units=rollout_units, recorded_report=recorded_report)
                results = self._run(unit_store=unit_store, unit_groups=groups)
        except BaseException as exc:
            self.state = RunnerState.ABORTED if isinstance(exc, KeyboardInterrupt) else RunnerState.FAILED
            self._close_resources()
            raise
        finally:
            self.store, self.postprocessor = store, postprocessor
        for task in self.connection_report.selected_tasks:
            self._postprocess("task", task.task_id)
        self._postprocess("run", "completed")
        return results

    def _component_runtime(self):
        return {name: value for name, component in (("benchmark", self.benchmark), ("policy", self.policy))
                if (value := _runtime_metadata(component))}

    def _rollout_identity(self, report):
        def identity(component):
            provider = getattr(component, "rollout_identity", None)
            value = provider() if callable(provider) else _runtime_metadata(component)
            if not isinstance(value, dict):
                raise TypeError("rollout_identity() must return a mapping")
            return value

        return {
            "benchmark": [report.benchmark_name, report.benchmark_version, identity(self.benchmark)],
            "policy": [report.policy_name, report.policy_version, identity(self.policy)],
            "tasks": [{
                "id": str(task.task_id), "suite": task.suite_name, "name": task.task_name, "index": task.task_index,
                "instruction": task.natural_language_instruction, "maximum_steps": task.maximum_steps,
                "metadata": task.metadata,
            } for task in report.selected_tasks],
        }

    def _task_episodes(self, task, task_index, unit_store, unit_groups):
        if unit_store is None:
            for rollout_index in range(self.plan.rollout_count_per_task):
                yield execute_episode(self.plan, task, task_index, rollout_index, self.benchmark, self.policy, self.clock)
            return
        for unit, checksum in unit_groups[task_index]:
            traces = unit_store.read(unit, expected_manifest_sha256=checksum)
            if traces is None:
                raise ArtifactError(f"rollout unit disappeared during assembly: {unit.unit_id}")
            for trace in traces:
                yield trace, None

    def _run(self, *, unit_store=None, unit_groups=None):
        self._require(RunnerState.CONNECTED)
        self.state = RunnerState.RUNNING
        terminal_counts = Counter()
        metric_errors = 0
        episode_count = 0
        all_task_results = {}
        progress = ConsoleProgress(
            "Evaluation", total=len(self.connection_report.selected_tasks) * self.plan.rollout_count_per_task,
            unit="episode",
        )
        try:
            progress.start()
            for task_index, task in enumerate(self.connection_report.selected_tasks):
                episode_results = []
                stop_task = False
                for trace, error in self._task_episodes(task, task_index, unit_store, unit_groups):
                    self.store.write_episode_trace(self.plan.run_context.run_id, trace)
                    terminal_counts[trace.terminal_status.value] += 1
                    episode_count += 1
                    results = self._evaluate(trace)
                    metric_errors += sum(result.status is MetricStatus.ERROR for result in results)
                    self.store.write_episode_metric_results(
                        self.plan.run_context.run_id, task.task_id, trace.episode_context.episode_id, results
                    )
                    episode_results.extend(results)
                    progress.advance(detail=f"task={task.task_id} status={trace.terminal_status.value}")
                    required_errors = [result for result in results if result.metric_id in self.plan.required_metric_ids and result.status is MetricStatus.ERROR]
                    if error is not None or required_errors:
                        if isinstance(error, KeyboardInterrupt): raise error
                        if unit_store is not None:
                            raise ExperimentExecutionError("required metric failed during rollout unit assembly")
                        if self.plan.episode_error_policy is EpisodeErrorPolicy.STOP_RUN:
                            raise ExperimentExecutionError("episode failed under STOP_RUN policy") from error
                        if self.plan.episode_error_policy is EpisodeErrorPolicy.CONTINUE_RUN:
                            stop_task = True
                            break
                task_results = self._aggregate_task(task, episode_results)
                metric_errors += sum(result.status is MetricStatus.ERROR for result in task_results)
                self.store.write_task_metric_results(self.plan.run_context.run_id, task.task_id, task_results)
                all_task_results[str(task.task_id)] = task_results
                self._postprocess("task", task.task_id)
                if stop_task:
                    continue
            completed = self._final_manifest("completed", terminal_counts, episode_count, metric_errors,
                                             assembling=unit_store is not None)
            self.store.finalize_run(self.plan.run_context.run_id, completed)
            self.state = RunnerState.COMPLETED
            self._postprocess("run", "completed")
            return all_task_results
        except BaseException as exc:
            interrupted = isinstance(exc, KeyboardInterrupt)
            self.state = RunnerState.ABORTED if interrupted else RunnerState.FAILED
            status = "aborted" if interrupted else "failed"
            category = "interrupted" if interrupted else "runtime_failure"
            failed = self._final_manifest(
                status, terminal_counts, episode_count, metric_errors, type(exc).__name__, category,
                assembling=unit_store is not None,
            )
            try:
                self.store.mark_run_failed(self.plan.run_context.run_id, failed)
                self._postprocess("run", status)
            except Exception: pass
            raise
        finally:
            progress.close(status=self.state.value)
            self._close_resources()

    def close(self):
        if self.state is RunnerState.CLOSED: return
        self._close_resources()
        self.state = RunnerState.CLOSED

    def _evaluate(self, trace):
        return MetricEvaluator(self.metric_registry).evaluate(trace, self.plan.metric_configurations,
                                                             metric_ids=self.plan.enabled_metric_ids)

    def _aggregate_task(self, task, episode_results):
        from ovlab_metrics.execution import aggregate_task_metrics
        return aggregate_task_metrics(self.metric_registry, self.plan.enabled_metric_ids,
            _task_context(self.plan, task), episode_results, self.plan.metric_configurations,
            required_metric_ids=self.plan.required_metric_ids)

    def _final_manifest(
        self, status, terminal_counts, episodes, metric_errors,
        failure_type=None, failure_category=None, *, assembling=False,
    ):
        runtime = {
            name: value
            for name, value in (
                ("benchmark_runtime", _runtime_metadata(self.benchmark)),
                ("policy_runtime", _runtime_metadata(self.policy)),
            )
            if value
        }
        metadata = {"assembly_runtime": runtime} if assembling else runtime
        return {"status": status, "end_wall_time_utc_ns": self.clock.wall_time_utc_ns(), "task_count": len(self.connection_report.selected_tasks), "episode_count": episodes, "episode_counts_by_terminal_status": dict(sorted(terminal_counts.items())), "metric_error_count": metric_errors, "artifact_schema_version": "1.0.0", "failure_type": failure_type, "failure_category": failure_category, "metadata": metadata}

    def _close_resources(self):
        if self._resources_closed: return
        try:
            if self.policy is not None:
                self.policy.close()
        finally:
            if self.benchmark is not None:
                self.benchmark.close()
        self._resources_closed = True

    def _postprocess(self, scope, value):
        if self.postprocessor is None:
            return
        try:
            if scope == "task":
                self.postprocessor.task_finalized(self.plan.run_context.run_id, value)
            else:
                self.postprocessor.run_finalized(self.plan.run_context.run_id, value)
        except Exception as exc:
            recorder = getattr(self.postprocessor, "record_failure", None)
            if callable(recorder):
                try: recorder(self.plan.run_context.run_id, scope, exc)
                except Exception: pass
            warnings.warn(
                f"postprocessing {scope} report failed without changing canonical benchmark status: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )

    def _require(self, state):
        if self.state is not state: raise RunnerLifecycleError(f"operation requires {state.value}, current state is {self.state.value}")


def _task_context(plan, task):
    from ovlab_core.contracts import TaskContext
    return TaskContext(plan.run_context.run_id, task.task_id, task.suite_name, task.task_name, task.task_index, task.metadata)


def _runtime_metadata(component):
    provider = getattr(component, "runtime_metadata", None)
    if not callable(provider):
        return {}
    value = provider()
    if not isinstance(value, dict):
        raise TypeError("component runtime_metadata() must return a mapping")
    return value
