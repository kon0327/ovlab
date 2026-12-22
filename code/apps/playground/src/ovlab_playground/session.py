"""Single-owner mission and snapshot state machine. All simulator calls stay on one thread."""

from __future__ import annotations

import time
from collections.abc import Mapping
from uuid import uuid4

import numpy as np

from ovlab_core.compatibility import negotiate_capabilities
from ovlab_core.contracts import EpisodeContext, EpisodeId, RunContext, RunId, TaskId
from ovlab_policy_sdk import PolicyAdapter

from . import criteria
from .mission import Mission, MotionPreview, task_instruction, user_instruction
from .records import Recorder, plain
from .simulator import Simulator, coordinate


class Session:
    def __init__(self, simulator: Simulator, policy: PolicyAdapter | None, runs, exports, *,
                 seed, evaluate, providers, worker=None, connect_port=None, initial_port=None):
        self.simulator = simulator
        self.evaluate = evaluate
        self.worker = worker
        self.connect_port = connect_port
        self.bound_containers = {}
        self.closing = {}
        self.step_once = False
        self.live_mode = False
        self.speed = "1"
        self.run = RunContext(RunId("pg-" + uuid4().hex), time.time_ns(), "Playground", seed)
        self.models = {"physics": (None, {"id": "physics", "name": "No model · Physics only",
                                         "remote": False, "dynamic": False, "horizon": 0}, {})}
        if simulator.capabilities.action_spec.dimension == 7:
            preview = policy if isinstance(policy, MotionPreview) else MotionPreview(simulator.capabilities)
            self._register("preview", preview)
        if policy is None:
            initial = "physics"
        elif isinstance(policy, MotionPreview):
            initial = "preview"
        else:
            initial = f"tcp-{initial_port}" if initial_port else "endpoint"
            self._register(initial, policy)
        self.policy, self.identity, rpc = self.models[initial]
        self._use_observation(self.identity)
        self.records = Recorder(runs, exports, {
            "id": str(self.run.run_id), "seed": seed, "created_ns": self.run.created_wall_time_utc_ns,
            "providers": providers, "simulator": simulator.identity, "policy": self.identity, "rpc": rpc,
        })
        self.phase = "EDIT"
        self.mission = None
        self.goal = None
        self.last = None
        self.after = "reset_to_snapshot"
        self.selected = None
        self.snapshot = self.records.snapshot(simulator.capture(), None, "Initial scene")

    def _register(self, key, policy):
        caps = policy.initialize(self.run)
        report = negotiate_capabilities(self.simulator.capabilities, caps)
        observation = None
        for name, (_, capabilities) in getattr(self.simulator, "observations", {}).items():
            if negotiate_capabilities(capabilities, caps).compatible:
                observation = name
                break
        if observation is None:
            report.require_compatible()
        handshake = getattr(policy, "handshake", None) or {}
        model = handshake.get("model_identity", {})
        method = handshake.get("method_descriptor") or {}
        identity = {
            "id": key, "name": caps.component_name, "version": caps.component_version,
            "observation": observation,
            "family": caps.metadata.get("policy_family"),
            "remote": bool(handshake),
            "dynamic": caps.supports_dynamic_instructions, "horizon": caps.maximum_action_horizon,
            "checkpoint": (model.get("logical_resource_id") or model.get("repository")
                           if isinstance(model, Mapping) else str(model)),
            "adaptation_suite": method.get("adaptation_suite") if isinstance(method, Mapping) else None,
        }
        rpc = {field: handshake[field] for field in ("model_identity", "normalization_identity", "protocol_version")
               if field in handshake}
        self.models[key] = (policy, identity, rpc)

    def _use_observation(self, identity):
        if identity.get("observation"):
            self.simulator.observation_profile = identity["observation"]

    def _select(self, key):
        if not isinstance(key, str) or key not in self.models:
            raise ValueError("Choose a connected model")
        policy, identity, rpc = self.models[key]
        if identity["remote"] and self.simulator.identity["robot"] != "Mounted Panda":
            raise ValueError("Select Mounted Panda for LIBERO policy endpoints")
        self.policy, self.identity = policy, identity
        self._use_observation(identity)
        self.records.select(self.simulator.identity, identity, rpc)

    def _connect(self, port, project):
        if self.connect_port is None or type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("Choose a local OVLAB policy port in 1–65535")
        projects = self.records.document["providers"].get("policies", {})
        if project is not None and (not isinstance(project, str) or project not in projects):
            raise ValueError("Unknown policy project")
        if self.simulator.identity["robot"] != "Mounted Panda":
            raise ValueError("Select Mounted Panda for LIBERO policy endpoints")
        key = f"tcp-{port}"
        fresh = key not in self.models
        if fresh:
            policy = self.connect_port(port)
            try:
                self._register(key, policy)
            except ConnectionRefusedError as exc:
                policy.close()
                raise ValueError(f"No model is listening on port {port}. Start a model or check its port.") from exc
            except Exception:
                policy.close()
                raise
        if project is not None:
            identity = self.models[key][1]
            family = identity["family"] or identity["name"].removeprefix("ovlab-")
            if family.replace("-", "_") not in projects[project]:
                if fresh:
                    self.models.pop(key)[0].close()
                raise ValueError(f"Port {port} serves {identity['name']}. Check the deployment family.")
        self._select(key)

    def sync_services(self, services):
        """Retire adapters when a previously identified container stops or is replaced."""
        if self.mission:
            return
        active = {f"tcp-{row['port']}": row["container_id"] for row in services}
        for key, (policy, identity, _) in list(self.models.items()):
            if not identity["remote"] or not key.startswith("tcp-"):
                continue
            previous = self.bound_containers.get(key)
            if previous and previous != active.get(key):
                if policy is self.policy:
                    self._select("physics")
                self.models.pop(key)
                self.bound_containers.pop(key, None)
                closing = self.closing.pop(policy, None)
                if closing and not closing.done():
                    closing.add_done_callback(lambda _, adapter=policy: self._retire(adapter))
                else:
                    self._retire(policy)
            elif key in active:
                self.bound_containers[key] = active[key]

    @staticmethod
    def _retire(policy):
        try:
            policy.close()
        except (RuntimeError, OSError):
            pass

    def _robot_changed(self):
        # A snapshot can restore a robot outside the attached model's profile.
        self._select("physics" if self.identity["remote"] and self.simulator.identity["robot"] != "Mounted Panda"
                     else self.identity["id"])

    def state(self):
        mission = self.mission
        options = self.simulator.goal_options()
        if mission:
            status = mission.goal_status
        else:
            # Removing an object or restoring a snapshot can invalidate a
            # selection. Keep the rule visible for repair, never retarget it.
            try:
                status = criteria.evaluate(criteria.validate(self.goal, options), self.simulator.measure)
            except ValueError as exc:
                status = {"error": str(exc)}
        return {"type": "state", "phase": self.phase, "session": str(self.run.run_id),
                "scene": self.simulator.scene(), "assets": self.simulator.assets, "goal_options": options,
                "robots": self.simulator.robots, "speed": self.speed, "can_connect": self.connect_port is not None,
                "live_mode": self.live_mode, "mission_id": str(mission.context.episode_id) if mission else None,
                "models": [entry[1] for entry in self.models.values()],
                "waiting": bool(mission and mission.pending), "stepping": self.step_once,
                "selected": self.selected, "policy": self.identity, "after_mission": self.after,
                "video_fps": self.records.video_fps, "video_error": self.records.video_error,
                "recordings": [{"id": row["id"], "fps": row["video_fps"], "url": "/reports/" + row["video"]}
                               for row in self.records.document["missions"] if row["video"]] if not mission else [],
                "snapshots": self.records.document["snapshots"], "snapshot": self.snapshot,
                "live": mission.live() if mission else None,
                "goal": self.goal, "goal_status": status,
                "instruction": mission.instructions[-1].text if mission else None,
                "pending": bool(mission and self.policy and mission.changes[-1]["effective_step"] is None),
                "remaining": len(mission.remaining) if mission else 0,
                "prediction": mission.chunks[-1] if mission and mission.chunks and (
                    not mission.interventions or mission.chunks[-1]["step"] >= mission.interventions[-1]["step"]) else None,
                "last": self.last}

    def render(self):
        frames, trajectory = self.simulator.render(self.mission.remaining if self.mission else np.empty((0, 0)))
        if self.records.video_due(self.mission):
            self.records.sample_video(self.mission, frames[0])
        return frames, trajectory

    def _save(self, label):
        self.snapshot = self.records.snapshot(self.simulator.capture(), self.snapshot, label)

    def _restore(self, snapshot):
        previous = self.simulator.identity["robot"]
        self.simulator.restore(self.records.load(snapshot))
        if previous != self.simulator.identity["robot"]:
            self._robot_changed()
        self.snapshot = snapshot
        self.selected = None

    def _start(self, message):
        limit = message.get("max_steps", 280)
        if type(limit) is not int or not 1 <= limit <= 2000:
            raise ValueError("Step limit must be an integer in 1–2000")
        goal = criteria.validate(message.get("goal", self.goal), self.simulator.goal_options())
        index = len(self.records.document["missions"])
        name = EpisodeId(f"m{index + 1:03d}")
        event = user_instruction(name, message.get("text"))
        context = EpisodeContext(self.run.run_id, TaskId("playground/interactive"), name, index,
                                 self.run.seed, task_instruction(event))
        mission = Mission(context, self.snapshot, self.simulator.scene(), limit, goal, [event])
        mission.goal_status = criteria.evaluate(goal, self.simulator.measure)
        if self.policy is not None:
            closing = self.closing.get(self.policy)
            if closing is not None:
                if not closing.done():
                    raise ValueError("The previous model request is still finishing")
                self.closing.pop(self.policy).result()
            self.policy.reset_episode(context)
        self.goal, self.mission = goal, mission
        self.records.video_error = None
        self.phase = "RUNNING"

    def _finish(self, outcome, source=None):
        mission = self.mission
        live = mission.live()
        trace = mission.trace(outcome)
        self.phase = "EDIT"
        self.step_once = False
        self.mission = None
        try:
            if self.policy is not None:
                if self.worker and mission.pending:
                    # The policy worker is serial. Never close an episode
                    # concurrently with its last RPC or block the editor on it.
                    self.closing[self.policy] = self.worker.submit(self.policy.end_episode, mission.context)
                else:
                    self.policy.end_episode(mission.context)
        finally:
            # The normal viewport update comes after restoring the start snapshot.
            if self.records.video_due(mission, final=True):
                try:
                    frames, _ = self.simulator.render(mission.remaining)
                    self.records.sample_video(mission, frames[0])
                except Exception as exc:
                    self.records.video_failed(mission, exc)
            self._save(f"{mission.context.episode_id} · {outcome}")
            metrics = {**live, "outcome": outcome, "success_source": source, "goal_status": mission.goal_status,
                       "success": outcome == "success" if source else None,
                       "episode": {item.metric_id: {"version": item.metric_version, "status": item.status.value,
                                                   "value": plain(item.value), "unit": item.unit, "reason": item.reason}
                                   for item in self.evaluate(trace)}}
            self.last = self.records.save(mission, metrics, self.snapshot)
            if self.after == "reset_to_snapshot":
                self._restore(mission.start_snapshot)

    def advance(self):
        mission = self.mission
        if not mission:
            raise ValueError("No active mission")
        try:
            if not mission.advance(self.simulator, self.policy, self.worker):
                return False
            self.step_once = False
            mission.goal_status = criteria.evaluate(mission.goal, self.simulator.measure)
        except Exception:
            self._finish("error")
            raise
        if mission.goal_status and mission.goal_status["met"]:
            self._finish("success", "predicate")
        elif len(mission.steps) == mission.limit:
            self._finish("timeout", "predicate" if mission.goal else None)
        return True

    def _check_transform(self, message):
        if self.mission:
            if not self.live_mode or message.get("mission_id") != str(self.mission.context.episode_id):
                raise ValueError(f"Command unavailable in {self.phase}. Use Live mode to move objects outside edit mode.")
        elif message.get("mission_id") is not None:
            raise ValueError("That mission has already ended.")

    def preview(self, message):
        self._check_transform(message)
        return self.simulator.preview(message)

    def command(self, message):
        if not isinstance(message, dict) or not isinstance(message.get("type"), str):
            raise ValueError("Expected a Playground command")
        op = message["type"]
        if op == "camera.orbit":
            self.simulator.orbit(coordinate(message.get("azimuth"), -360, 360),
                                 coordinate(message.get("elevation"), -88, -8),
                                 coordinate(message.get("distance"), 0.6, 3.2))
        elif op == "engine.speed":
            if message.get("speed") not in ("1", "2", "max"):
                raise ValueError("Choose 1×, 2× or maximum speed")
            self.speed = message["speed"]
        elif op == "session.set":
            if message.get("after_mission") not in ("reset_to_snapshot", "keep_state"):
                raise ValueError("Unknown reset mode")
            self.after = message["after_mission"]
        elif op == "live.set":
            if type(message.get("enabled")) is not bool:
                raise ValueError("Choose whether to enable Live mode")
            self.live_mode = message["enabled"]
        elif op == "pick":
            self._check_transform(message)
            if "id" in message:
                name = message["id"]
                if name is not None and name not in [item["id"] for item in self.simulator.scene()["objects"]]:
                    raise ValueError("Select a scene object")
                self.selected = name
            else:
                self.selected = self.simulator.pick(coordinate(message.get("x"), 0, 1),
                                                    coordinate(message.get("y"), 0, 1))
        elif op == "scene.update":
            self._check_transform(message)
            self.selected = self.simulator.edit(op, message)
            if self.mission:
                item = next(o for o in self.simulator.scene()["objects"] if o["id"] == self.selected)
                self.mission.moved(item)
                self.mission.goal_status = criteria.evaluate(self.mission.goal, self.simulator.measure)
            else:
                self._save("Update object")
        elif self.phase == "EDIT":
            if op == "goal.set":
                if "goal" not in message:
                    raise ValueError("Provide criteria or null for operator verdict.")
                self.goal = criteria.validate(message["goal"], self.simulator.goal_options())
            elif op == "video.configure":
                self.records.configure_video(message.get("fps"))
            elif op == "model.select":
                self._select(message.get("id"))
            elif op == "model.connect":
                self._connect(message.get("port"), message.get("project"))
            elif op == "robot.select":
                name = message.get("name")
                if name not in self.simulator.robots:
                    raise ValueError("Choose an available robot")
                if name != self.simulator.identity["robot"]:
                    self.simulator.select_robot(name)
                    self._robot_changed()
                    self.selected = None
                    self._save(name)
            elif op == "robot.jog":
                axis, direction = message.get("axis"), message.get("direction")
                if type(axis) is not int or axis not in (0, 1, 2, 6) or type(direction) is not int or direction not in (-1, 1):
                    raise ValueError("Choose a robot axis and a direction")
                command = np.zeros(7, dtype=np.float32)
                command[axis] = direction * (1 if axis == 6 else 0.4)
                before = self.simulator.capture()
                try:
                    for _ in range(8 if axis == 6 else 3):
                        self.simulator.advance(command)
                    self.simulator.sample_sensors()
                except Exception:
                    self.simulator.restore(before)
                    raise
                self._save("Gripper" if axis == 6 else "Jog " + "XYZ"[axis])
            elif op in ("scene.add", "scene.remove"):
                self.selected = self.simulator.edit(op, message)
                self._save(op.split(".")[1].capitalize() + " object")
            elif op == "snapshot.save":
                self._save("Manual save")
            elif op == "snapshot.restore":
                self._restore(message.get("id"))
            elif op == "mission.start":
                self._start(message)
            else:
                raise ValueError("Command requires an active mission or is unknown")
        elif op == "mission.pause" and self.phase == "RUNNING":
            self.phase = "PAUSED"
        elif op == "mission.resume" and self.phase == "PAUSED":
            self.step_once = False
            self.phase = "RUNNING"
        elif op == "mission.step" and self.phase == "PAUSED":
            self.step_once = not self.advance()
        elif op == "mission.stop":
            self._finish("stopped")
        elif op == "mission.verdict" and type(message.get("success")) is bool:
            if self.mission.goal:
                raise ValueError("Choose Operator verdict before starting a manually scored mission.")
            self._finish("success" if message["success"] else "failure", "operator")
        elif op == "mission.update_instruction":
            if not self.identity["dynamic"]:
                raise ValueError("This policy accepts instructions only at mission start")
            self.mission.revise(message.get("text"), message.get("flush", False))
        else:
            raise ValueError(f"Command unavailable in {self.phase}")
