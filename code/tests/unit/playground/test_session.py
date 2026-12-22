"""CPU contracts for exploratory missions. No native renderer, checkpoints or socket required."""

from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from helpers.mock_benchmark import MockBenchmark
from helpers.mock_policy import MockPolicy
from ovlab_benchctl.cli_commands.playground import _configure_renderer, _episode_metrics
from ovlab_benchctl.command_parser import build_parser
from ovlab_benchctl.extensions import ExtensionCatalog
from ovlab_core.contracts import (
    ContractCompatibilityError, InstructionSource, PolicyObservation, RunContext, RunId, StepId,
)
from ovlab_playground.session import Session
from ovlab_remote_policy.protocol import (
    episode_context_from_wire, episode_context_to_wire, observation_to_predict_payload,
    predict_payload_to_observation,
)


ROOT = Path(__file__).resolve().parents[4]


class Table:
    identity = {"workspace": "test", "robot": "simulated"}
    robots = ("simulated", "Mounted Panda", "Sawyer")
    assets = ("block",)

    def __init__(self):
        self.capabilities = MockBenchmark().initialize(RunContext(RunId("test"), 0, "test", 0))
        self.position = 0

    def capture(self):
        return {"position": np.array(self.position), "robot": np.array(self.identity["robot"])}

    def restore(self, state):
        self.position = int(state["position"])
        self.select_robot(str(state["robot"]))

    def select_robot(self, name):
        self.identity = {**self.identity, "robot": name}

    def sample_sensors(self):
        pass

    def advance(self, action):
        self.position += 1

    def scene(self):
        return {"position": self.position}

    def goal_options(self):
        return {"objects": ["block", "plate"], "drawers": ["drawer"],
                "containers": ["drawer"], "surfaces": ["rack"]}

    def measure(self, rule):
        if rule["predicate"] in ("lifted", "distance"):
            return self.position
        return self.position >= 2

    def orbit(self, azimuth, elevation, distance):
        raise AssertionError("Invalid camera arguments reached the provider")

    def edit(self, operation, command):
        self.position = 10
        return "block"

    def observe(self, step, instruction, timestamp_ns):
        return PolicyObservation(step, timestamp_ns, instruction)


class ChunkPolicy(MockPolicy):
    def __init__(self, *, dynamic=True):
        super().__init__(horizon=8)
        self.dynamic = dynamic
        self.received = []

    def _initialize(self, context):
        return replace(super()._initialize(context), supports_dynamic_instructions=self.dynamic)

    def _reset_episode(self, context):
        # Exercise the actual RPC 2.0 schemas including their source restriction.
        assert episode_context_from_wire(episode_context_to_wire(context)) == context
        super()._reset_episode(context)

    def _predict(self, observation):
        wire = observation_to_predict_payload(observation, episode_id="test")
        _, decoded = predict_payload_to_observation(wire)
        self.received.append(decoded.instruction)
        return super()._predict(observation)


def session(tmp_path, policy=None, evaluate=lambda trace: ()):
    return Session(Table(), policy or ChunkPolicy(), tmp_path / "runs", tmp_path / "exports",
                   seed=3, evaluate=evaluate, providers={})


def test_change_boundary_flush_and_recording(tmp_path):
    catalog = ExtensionCatalog(ROOT)
    reference, evaluate = _episode_metrics(ROOT, catalog)
    assert reference.startswith("module://")
    app = session(tmp_path, evaluate=evaluate)
    app.command({"type": "mission.start", "text": "move", "max_steps": 10})
    app.advance()
    app.command({"type": "mission.update_instruction", "text": "lift"})
    for _ in range(7):
        app.advance()
    assert [i.text for i in app.policy.received] == ["move"]
    app.advance()
    assert app.policy.received[-1].text == "lift"
    app.command({"type": "mission.update_instruction", "text": "<script>throw 1</script>", "flush": True})
    app.advance()
    assert app.phase == "EDIT"
    assert app.simulator.position == 0
    assert len(app.policy.received) == 3
    assert all(i.source == InstructionSource.BENCHMARK for i in app.policy.received)
    assert app.policy.received[2].supersedes == app.policy.received[1].instruction_id

    root = tmp_path / "runs" / "playground" / str(app.run.run_id)
    path = root / "missions/m001"
    events = [json.loads(line) for line in (path / "instructions.jsonl").read_text().splitlines()]
    assert [e["effective_step"] for e in events] == [0, 8, 9]
    assert [e["requested_step"] for e in events] == [0, 1, 9]
    assert events[2]["supersedes"] == events[1]["instruction_id"]
    assert all(e["source"] == "user" for e in events)
    summary = json.loads((path / "mission.json").read_text())
    assert summary["instruction_events"] == events
    metrics = summary["metrics"]
    assert metrics["outcome"] == "timeout" and metrics["success"] is None
    assert metrics["episode"]["system.inference_latency"]["status"] == "available"
    assert metrics["episode"]["failure.collision_rate"]["status"] == "unavailable"
    with np.load(path / "trace_lite.npz", allow_pickle=False) as trace:
        assert trace["chunk_indices"].tolist() == [*range(8), 0, 0]
    checksums = json.loads((path / "checksums.json").read_text())
    assert checksums == {p.name: sha256(p.read_bytes()).hexdigest() for p in path.iterdir()
                         if p.name != "checksums.json"}
    report = tmp_path / "exports" / "playground" / str(app.run.run_id) / "m001.html"
    assert "&lt;script&gt;" in report.read_text() and "<script>" not in report.read_text()
    assert not list((tmp_path / "runs").rglob("*.html"))
    assert not list(tmp_path.rglob("manifest.json"))


def test_snapshot_branching_and_verdict(tmp_path):
    app = session(tmp_path)
    app.command({"type": "scene.add", "asset": "block"})
    app.command({"type": "session.set", "after_mission": "keep_state"})
    app.command({"type": "mission.start", "text": "move"})
    app.command({"type": "mission.pause"})
    with pytest.raises(ValueError):
        app.command({"type": "snapshot.restore", "id": "s000"})
    with pytest.raises(ValueError):
        app.command({"type": "scene.update"})
    app.command({"type": "mission.step"})
    assert app.phase == "PAUSED"
    app.command({"type": "mission.resume"})
    app.command({"type": "mission.verdict", "success": False})
    assert app.last["metrics"]["success_source"] == "operator"
    assert app.last["metrics"]["success"] is False
    app.command({"type": "mission.start", "text": "continue"})
    assert app.mission.scene == {"position": 11}
    assert len(app.mission.remaining) == 0
    app.command({"type": "mission.stop"})
    assert app.last["metrics"]["success"] is None
    app.command({"type": "snapshot.restore", "id": "s000"})
    goal = {"match": "all", "conditions": [{"object": "block", "predicate": "on", "target": "plate"}]}
    app.command({"type": "mission.start", "goal": goal, "text": "finish"})
    app.advance()
    app.advance()
    assert app.last["metrics"]["success_source"] == "predicate"
    assert app.last["metrics"]["success"] is True
    assert app.records.document["snapshots"][-1]["parent"] == "s000"
    with pytest.raises(ValueError):
        app.command({"type": "snapshot.restore", "id": "../s000"})
    (app.records.root / "snapshots/s000.npz").write_bytes(b"edited")
    with pytest.raises(ValueError, match="checksum"):
        app.command({"type": "snapshot.restore", "id": "s000"})


def test_nested_scene_conditions_live_and_final_readings(tmp_path):
    app = session(tmp_path)
    goal = {"match": "all", "conditions": [
        {"predicate": "lifted", "object": "block", "cm": 1},
        {"match": "any", "conditions": [
            {"predicate": "distance", "object": "block", "target": "plate", "cm": 2, "not": True},
            {"predicate": "open", "object": "drawer", "not": True}
        ]}
    ]}
    app.command({"type": "goal.set", "goal": goal})
    assert not app.state()["goal_status"]["met"]
    app.command({"type": "mission.start", "text": "lift"})
    with pytest.raises(ValueError):
        app.command({"type": "goal.set", "goal": None})
    with pytest.raises(ValueError):
        app.command({"type": "mission.verdict", "success": True})
    app.advance()
    checks = app.state()["goal_status"]["conditions"]
    assert checks[0]["cm"] == 1 and not checks[0]["met"]
    assert checks[1]["met"] and [c["met"] for c in checks[1]["conditions"]] == [False, True]
    app.advance()
    assert app.phase == "EDIT" and app.last["metrics"]["success"]
    assert not app.state()["goal_status"]["met"]  # Scene was reset.
    final = app.last["metrics"]["goal_status"]
    assert final["met"] and [c["met"] for c in final["conditions"][1]["conditions"]] == [True, False]
    record = json.loads((app.records.root / "missions/m001/mission.json").read_text())
    assert app.state()["goal"] == record["goal"] == goal
    assert record["metrics"]["goal_status"] == final
    report = (app.records.reports / "m001.html").read_text()
    assert "Any · Met" in report and "2 cm" in report and "NOT" in report
    app.command({"type": "mission.start", "text": "again", "max_steps": 1})
    app.advance()
    assert app.last["metrics"]["success"] is False
    app.command({"type": "goal.set", "goal": None})
    assert app.state()["goal_status"] is None


def test_missing_goal_object_requires_repair_before_run(tmp_path):
    app = session(tmp_path)
    rule = {"predicate": "inside", "object": "block", "target": "drawer", "not": True}
    app.command({"type": "goal.set", "goal": {"match": "any", "conditions": [rule]}})
    app.simulator.goal_options = lambda: {"objects": ["plate"], "drawers": [], "containers": [], "surfaces": []}
    assert "error" in app.state()["goal_status"]
    with pytest.raises(ValueError, match="object"):
        app.command({"type": "mission.start", "text": "lift"})
    assert app.phase == "EDIT"
    app.command({"type": "goal.set", "goal": None})
    app.command({"type": "mission.start", "text": "manual"})
    app.command({"type": "mission.verdict", "success": True})
    assert app.last["metrics"]["success_source"] == "operator"


@pytest.mark.parametrize("rule", [
    {"predicate": "on", "object": "block", "target": "block"},
    {"predicate": "touching", "object": "block", "target": "missing", "not": True},
    {"predicate": "inside", "object": "block", "target": "plate"},
    {"predicate": "open", "object": "block"},
    {"predicate": "open", "object": "drawer", "not": 1},
    {"predicate": "open", "object": "drawer", "target": "block"},
    {"predicate": "lifted", "object": "block", "cm": True},
    {"predicate": "lifted", "object": "block", "cm": float("nan")},
    {"predicate": "distance", "object": "block", "target": "plate", "cm": 0},
    {"predicate": "distance", "object": "block", "target": "plate", "cm": 301},
    {"match": "any", "conditions": []},
    {"match": "all", "conditions": [{"match": "all", "conditions": [{"object": "drawer", "predicate": "open"}]}]},
    "Bowl on plate (original pair)",
])
def test_invalid_criteria_rejected_before_episode(tmp_path, rule):
    app = session(tmp_path)
    with pytest.raises(ValueError):
        app.command({"type": "mission.start", "goal": {"match": "all", "conditions": [rule]}, "text": "move"})
    assert app.phase == "EDIT" and app.mission is None


def test_incompatible_policy_rejected_before_recording(tmp_path):
    class Incompatible(ChunkPolicy):
        def _initialize(self, context):
            result = super()._initialize(context)
            return replace(result, output_action_spec=replace(result.output_action_spec, control_frequency_hz=17.0))

    with pytest.raises(ContractCompatibilityError, match="ACTION_CONTROL_FREQUENCY_MISMATCH"):
        session(tmp_path, Incompatible())
    assert not list(tmp_path.iterdir())


def test_guards_and_static_policy(tmp_path):
    app = session(tmp_path, ChunkPolicy(dynamic=False))
    for op in (None, {}, {"type": "mission.step"}, {"type": "session.set", "after_mission": "bogus"},
               {"type": "camera.orbit", "azimuth": float("nan")},
               {"type": "mission.start", "text": " "}, {"type": "mission.start", "text": "x", "max_steps": True}):
        with pytest.raises(ValueError):
            app.command(op)
    app.command({"type": "mission.start", "text": "move"})
    with pytest.raises(ValueError, match="only at mission start"):
        app.command({"type": "mission.update_instruction", "text": "lift"})
    with pytest.raises(ValueError):
        app.command({"type": "mission.verdict", "success": 1})
    assert len(app.mission.instructions) == 1


def test_invalid_prediction_ends_episode_and_records_error(tmp_path):
    class Stale(ChunkPolicy):
        def _predict(self, observation):
            return replace(super()._predict(observation), step_id=StepId("previous"))

    app = session(tmp_path, Stale())
    app.command({"type": "mission.start", "text": "move"})
    with pytest.raises(ValueError, match="stale"):
        app.advance()
    assert app.phase == "EDIT" and app.last["metrics"]["outcome"] == "error"
    assert app.simulator.position == 0


def test_rejected_action_preserves_prediction_and_recovers(tmp_path, monkeypatch):
    def reject(action):
        raise ValueError("Action out of bounds")

    traces = []
    app = session(tmp_path, evaluate=lambda trace: traces.append(trace) or ())
    app.command({"type": "mission.start", "text": "move"})
    with monkeypatch.context() as patch:
        patch.setattr(app.simulator, "advance", reject)
        with pytest.raises(ValueError, match="out of bounds"):
            app.advance()
    assert app.phase == "EDIT" and app.last["metrics"]["outcome"] == "error"
    assert app.last["metrics"]["steps"] == 0
    assert len(traces[0].policy_predictions) == 1
    assert not traces[0].executed_actions
    with np.load(app.records.root / "missions/m001/trace_lite.npz") as trace:
        assert all(len(trace[key]) == 0 for key in trace.files)
    app.command({"type": "mission.start", "text": "retry", "max_steps": 1})
    app.advance()
    assert app.last["metrics"]["steps"] == 1


def test_physics_is_independent_of_policy_and_robot_switch_is_restorable(tmp_path):
    app = Session(Table(), None, tmp_path / "runs", tmp_path / "exports",
                  seed=0, evaluate=lambda trace: (), providers={})
    assert app.state()["policy"]["id"] == "physics" and app.policy is None
    app.command({"type": "robot.select", "name": "Sawyer"})
    assert app.simulator.identity["robot"] == "Sawyer"
    app.command({"type": "engine.speed", "speed": "max"})
    app.command({"type": "mission.start", "text": "settle", "max_steps": 12})
    for bad in [{"type": "robot.select", "name": "simulated"}, {"type": "model.select", "id": "physics"},
                {"type": "robot.jog", "axis": 0, "direction": 1}, {"type": "engine.speed", "speed": 0}]:
        with pytest.raises(ValueError):
            app.command(bad)
    for _ in range(12):
        assert app.advance()
    assert app.last["metrics"]["predictions"] == 0
    directory = app.records.root / "missions/m001"
    summary = json.loads((directory / "mission.json").read_text())
    assert summary["robot"] == "Sawyer" and summary["policy"]["id"] == "physics"
    assert not (directory / "introspection.jsonl").read_text()
    with np.load(directory / "trace_lite.npz") as trace:
        assert trace["actions"].shape == (12, 3) and np.all(trace["actions"] == 0)
        assert trace["chunk_indices"].tolist() == [-1] * 12
    app.command({"type": "snapshot.restore", "id": "s000"})
    assert app.simulator.identity["robot"] == "simulated"
    with pytest.raises(ValueError):
        app.command({"type": "robot.jog", "axis": -1, "direction": 1})
    app.command({"type": "robot.jog", "axis": 2, "direction": 1})
    assert app.simulator.position == 3


def test_async_policy_never_applies_superseded_or_stopped_request(tmp_path):
    entered, release = Event(), Event()
    request_ids = set()

    class Slow(ChunkPolicy):
        def _predict(self, observation):
            assert observation.step_id not in request_ids
            request_ids.add(observation.step_id)
            entered.set()
            assert release.wait(5)
            return super()._predict(observation)

    with ThreadPoolExecutor(max_workers=1) as worker:
        app = Session(Table(), Slow(), tmp_path / "runs", tmp_path / "exports",
                      seed=0, evaluate=lambda trace: (), providers={}, worker=worker)
        app.command({"type": "mission.start", "text": "old"})
        assert not app.advance() and entered.wait(1)
        app.command({"type": "mission.pause"})
        app.command({"type": "mission.update_instruction", "text": "new", "flush": True})
        app.command({"type": "mission.step"})
        assert app.step_once and app.simulator.position == 0
        release.set()
        app.mission.pending[0].result(timeout=2)
        assert not app.advance()  # Discard the old result.
        assert not app.advance()  # Start a request with the edited task.
        app.mission.pending[0].result(timeout=2)
        assert app.advance() and not app.step_once
        assert app.phase == "PAUSED" and app.simulator.position == 1
        assert [x["effective_step"] for x in app.mission.changes] == [None, 0]
        assert [event.text for event in app.policy.received] == ["old", "new"]
        assert len(request_ids) == 2
        release.clear()
        entered.clear()
        app.command({"type": "mission.update_instruction", "text": "stop", "flush": True})
        app.command({"type": "mission.step"})
        assert entered.wait(1)
        app.command({"type": "mission.stop"})
        assert app.phase == "EDIT" and not app.closing[app.policy].done()
        app.command({"type": "model.select", "id": "physics"})
        app.command({"type": "mission.start", "text": "free", "max_steps": 1})
        assert app.advance() and app.last["metrics"]["predictions"] == 0
        release.set()
        app.command({"type": "model.select", "id": "endpoint"})
        app.closing[app.policy].result(timeout=2)
        assert app.simulator.position == 0


def test_model_connection_respects_compatibility_and_saved_identity(tmp_path):
    class Connected(ChunkPolicy):
        handshake = {"model_identity": {"logical_resource_id": "test-model"}}

        def _initialize(self, context):
            return replace(super()._initialize(context), metadata={"policy_family": "test-family"})

    sim = Table()
    sim.select_robot("Mounted Panda")
    app = Session(sim, None, tmp_path / "runs", tmp_path / "exports",
                  seed=0, evaluate=lambda trace: (), providers={"policies": {"example": ["test_family"]}},
                  connect_port=lambda port: Connected())
    for invalid in [True, 0, 65536, "unix:/path"]:
        with pytest.raises(ValueError):
            app.command({"type": "model.connect", "port": invalid})
    app.command({"type": "model.connect", "project": "example", "port": 8000})
    assert app.identity["checkpoint"] == "test-model"
    attached = app.policy
    services = [{"port": 8000, "container_id": "first"}]
    app.sync_services(services)
    for text in ("move", "move again"):
        app.command({"type": "mission.start", "text": text, "max_steps": 1})
        app.advance()
        app.sync_services(services)
        assert app.policy is attached and app.state()["policy"]["id"] == "tcp-8000"
    assert len(attached.received) == 2
    app.command({"type": "robot.select", "name": "Sawyer"})
    assert app.identity["id"] == "physics"
    with pytest.raises(ValueError, match="Panda"):
        app.command({"type": "model.select", "id": "tcp-8000"})
    summary = json.loads((app.records.root / "missions/m001/mission.json").read_text())
    assert summary["robot"] == "Mounted Panda" and summary["policy"]["checkpoint"] == "test-model"
    app.command({"type": "robot.select", "name": "Mounted Panda"})
    app.command({"type": "model.select", "id": "tcp-8000"})
    app.sync_services([{"port": 8000, "container_id": "first"}])
    assert app.bound_containers == {"tcp-8000": "first"}
    app.sync_services([{"port": 8000, "container_id": "replacement"}])
    assert app.identity["id"] == "physics" and "tcp-8000" not in app.models
    app.command({"type": "model.connect", "project": "example", "port": 8000})
    app.sync_services([{"port": 8000, "container_id": "replacement"}])
    app.sync_services([])
    assert not app.bound_containers and app.identity["id"] == "physics"


def test_live_edit_invalidates_pending_and_buffered_predictions(tmp_path):
    with ThreadPoolExecutor(max_workers=1) as worker:
        app = session(tmp_path)
        app.worker = worker
        app.simulator.scene = lambda: {"objects": [{"id": "block", "pose": [app.simulator.position, 0, 1]}]}
        app.simulator.preview = lambda message: ("image", [10, 0, 1])
        app.command({"type": "mission.start", "text": "move"})
        update = {"type": "scene.update", "id": "block", "mission_id": app.state()["mission_id"]}
        with pytest.raises(ValueError, match="Live mode"):
            app.command(update)
        app.command({"type": "live.set", "enabled": True})
        assert not app.advance()
        app.mission.pending[0].result(timeout=2)
        app.command({"type": "pick", "id": "block", "mission_id": update["mission_id"]})
        assert app.preview(update)[0] == "image"
        app.command(update)
        assert not app.advance() and app.simulator.position == 10
        assert not app.advance()
        app.mission.pending[0].result(timeout=2)
        assert app.advance() and len(app.mission.remaining) == 7
        app.command({"type": "mission.pause"})
        app.command(update)
        assert not len(app.mission.remaining)
        assert app.state()["prediction"] is None
        assert app.state()["live"]["interventions"] == 2
        assert len(app.state()["snapshots"]) == 1
        for op in ("robot.select", "scene.add", "scene.remove"):
            with pytest.raises(ValueError):
                app.command({"type": op})
        app.command({"type": "mission.stop"})
        assert app.simulator.position == 0
        record = json.loads((app.records.root / "missions/m001/mission.json").read_text())
        assert [event["step"] for event in record["scene_edits"]] == [0, 1]
        assert "Live edits" in (app.records.reports / "m001.html").read_text()
        assert record["metrics"]["instruction_changes"] == 0
        with pytest.raises(ValueError, match="ended"):
            app.command(update)
        app.command({"type": "mission.start", "text": "again"})
        with pytest.raises(ValueError):
            app.command(update)


def test_gizmo_selection_and_preview_are_edit_only(tmp_path):
    app = session(tmp_path)
    app.simulator.scene = lambda: {"objects": [{"id": "block"}]}
    app.simulator.preview = lambda command: ("frame", [command["x"], 0, 1])
    app.simulator.pick = lambda x, y: "block" if x < .5 else None
    app.command({"type": "pick", "x": .3, "y": .4})
    assert app.selected == "block"
    app.command({"type": "pick", "id": None})
    assert app.selected is None
    with pytest.raises(ValueError):
        app.command({"type": "pick", "id": "robot"})
    app.command({"type": "pick", "id": "block"})
    change = {"id": "block", "x": .15, "y": 0, "axis": "z", "degrees": 45}
    assert app.preview(change) == ("frame", [.15, 0, 1])
    assert len(app.state()["snapshots"]) == 1
    app.command({"type": "scene.update", **change})
    assert len(app.state()["snapshots"]) == 2
    app.command({"type": "mission.start", "text": "move"})
    for phase in ("RUNNING", "PAUSED"):
        if phase == "PAUSED":
            app.command({"type": "mission.pause"})
        with pytest.raises(ValueError, match="edit mode"):
            app.preview(change)
        with pytest.raises(ValueError, match=phase):
            app.command({"type": "scene.update", **change})
        with pytest.raises(ValueError, match=phase):
            app.command({"type": "pick", "id": "block"})


def test_video_samples_simulation_steps_and_final_frame(tmp_path, monkeypatch):
    samples = []

    def writer(path, size, **kwargs):
        assert size == (6, 4) and kwargs["fps"] == 10
        try:
            while True:
                frame = yield
                samples.append(int(frame[0, 0, 0]))
        finally:
            Path(path).write_bytes(bytes(samples))

    monkeypatch.setitem(sys.modules, "imageio_ffmpeg",
                        SimpleNamespace(get_ffmpeg_exe=lambda: "ffmpeg", write_frames=writer))
    app = session(tmp_path)
    app.simulator.render = lambda actions: ([np.full((4, 6, 3), app.simulator.position, dtype=np.uint8)], [])
    for invalid in (True, 7, "10", -1):
        with pytest.raises(ValueError):
            app.command({"type": "video.configure", "fps": invalid})
    app.command({"type": "video.configure", "fps": 10})
    app.command({"type": "mission.start", "text": "move", "max_steps": 5})
    app.command({"type": "mission.pause"})
    with pytest.raises(ValueError, match="PAUSED"):
        app.command({"type": "video.configure", "fps": 0})
    app.command({"type": "mission.resume"})
    for _ in range(5):
        app.advance()
        app.render()
        app.render()
    assert samples == [2, 4, 5] and app.simulator.position == 0
    directory = app.records.root / "missions/m001"
    assert (directory / "video.mp4").read_bytes() == (app.records.reports / "m001.mp4").read_bytes()
    assert json.loads((directory / "checksums.json").read_text())["video.mp4"] == sha256(bytes(samples)).hexdigest()
    app.command({"type": "video.configure", "fps": 0})
    app.command({"type": "mission.start", "text": "move", "max_steps": 1})
    app.advance()
    assert app.last["video"] is None
    assert app.state()["recordings"] == [{"id": "m001", "fps": 10, "url": "/reports/m001.mp4"}]


def test_video_failure_preserves_mission(tmp_path):
    app = session(tmp_path)
    app.simulator.render = lambda actions: ([np.zeros((4, 6, 3), dtype=np.uint8)], [])

    def broken_encoder(*args, **kwargs):
        raise OSError("encoder unavailable")

    app.records.video_encoder = broken_encoder
    app.records.video_fps = 20
    app.command({"type": "mission.start", "text": "move", "max_steps": 1})
    app.advance()
    assert "encoder unavailable" in app.last["video_error"]
    assert app.state()["recordings"] == []
    assert (app.records.reports / "m001.html").is_file()
    assert (app.records.root / "missions/m001/trace_lite.npz").is_file()


def test_playground_wsl_uses_software_rendering_by_default():
    mode = build_parser().parse_args(["playground"]).renderer
    env = {"CUDA_VISIBLE_DEVICES": "1"}
    _configure_renderer(mode, wsl=True, environment=env)
    assert env == {"CUDA_VISIBLE_DEVICES": "1", "MUJOCO_GL": "egl",
                   "LIBGL_ALWAYS_SOFTWARE": "1", "GALLIUM_DRIVER": "llvmpipe"}
    native = {}
    _configure_renderer(mode, wsl=False, environment=native)
    assert native == {"MUJOCO_GL": "egl"}


@pytest.mark.parametrize("configured", [
    {"MUJOCO_GL": "glfw"}, {"GALLIUM_DRIVER": "d3d12"}, {"LIBGL_ALWAYS_SOFTWARE": "0"},
    {"MESA_LOADER_DRIVER_OVERRIDE": "iris"}, {"MUJOCO_EGL_DEVICE_ID": "1"},
])
def test_playground_auto_preserves_explicit_renderer(configured):
    env = dict(configured)
    _configure_renderer("auto", wsl=True, environment=env)
    assert env == {"MUJOCO_GL": "egl", **configured}


def test_playground_renderer_override():
    parser = build_parser()
    mode = parser.parse_args(["playground", "--renderer", "system"]).renderer
    env = {}
    _configure_renderer(mode, wsl=True, environment=env)
    assert env == {"MUJOCO_GL": "egl"}
    mode = parser.parse_args(["playground", "--renderer", "software"]).renderer
    env = {"GALLIUM_DRIVER": "d3d12", "LIBGL_ALWAYS_SOFTWARE": "0",
           "MUJOCO_EGL_DEVICE_ID": "1", "MESA_LOADER_DRIVER_OVERRIDE": "iris"}
    _configure_renderer(mode, wsl=False, environment=env)
    assert env == {"MUJOCO_GL": "egl", "GALLIUM_DRIVER": "llvmpipe", "LIBGL_ALWAYS_SOFTWARE": "1"}


def test_cli_video():
    parser = build_parser()
    assert not parser.parse_args(["playground"]).video
    assert parser.parse_args(["playground", "--video"]).video
    assert parser.parse_args(["playground", "--record-video"]).video
    assert parser.parse_args(["playground", "--video-fps", "10"]).video_fps == 10
    with pytest.raises(SystemExit):
        parser.parse_args(["playground", "--video-fps", "30"])


def test_cli_model_optional_and_endpoints_exclusive():
    parser = build_parser()
    assert parser.parse_args(["playground"]).policy_port is None
    assert parser.parse_args(["playground"]).port == 0
    assert parser.parse_args(["playground", "--port", "41230"]).port == 41230
    assert parser.parse_args(["playground", "--demo"]).demo
    assert parser.parse_args(["playground", "--policy-port", "8023"]).policy_port == 8023
    deployed = parser.parse_args(["playground", "--deploy", "openvla-oft", "--deploy-port", "8123", "--offline"])
    assert deployed.deploy == "openvla-oft" and deployed.deploy_port == 8123 and deployed.offline
    with pytest.raises(SystemExit):
        parser.parse_args(["playground", "--deploy", "openvla", "--policy-port", "8023"])
    with pytest.raises(SystemExit):
        parser.parse_args(["playground", "--policy-port", "8023", "--demo"])
