"""Draft native bridge for the registered LIBERO plugin and its robosuite runtime."""

from __future__ import annotations

from dataclasses import replace
from importlib import import_module
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from robosuite.models.objects import BallObject, BoxObject, CylinderObject, MujocoXMLObject
from robosuite.robots import ROBOT_CLASS_MAPPING

from .simulator import coordinate

_WIDTH, _HEIGHT = 800, 500
_TABLE_HEIGHT = 0.9
_CONTAINERS = {"akita_black_bowl", "white_bowl", "red_coffee_mug", "porcelain_mug"}
_ASSETS = {
    "stable_scanned_objects": ("akita_black_bowl", "plate", "white_bowl"),
    "stable_hope_objects": ("cream_cheese", "butter", "chocolate_pudding"),
    "turbosquid_objects": ("wine_bottle", "red_coffee_mug", "porcelain_mug", "black_book"),
}
_SHAPES = {
    "box": (BoxObject, [0.024] * 3, [0.91, 0.26, 0.16, 1]),
    "cylinder": (CylinderObject, [0.026, 0.045], [0.12, 0.62, 0.81, 1]),
    "sphere": (BallObject, [0.031], [0.96, 0.71, 0.12, 1]),
}
_STATE = mj.mjtState.mjSTATE_INTEGRATION
_ARMS = {"Mounted Panda": "MountedPanda", "Sawyer": "Sawyer", "KUKA iiwa": "IIWA"}


def _viewport_xml(xml):
    root = ET.fromstring(xml)
    # Allocate the free-camera buffer before the first texture upload.
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    view = visual.find("global")
    if view is None:
        view = ET.SubElement(visual, "global")
    view.set("offwidth", str(_WIDTH))
    view.set("offheight", str(_HEIGHT))
    # Sawyer's decorative head panels include open meshes. The head has
    # explicit link inertia and collision geometry separate from the panels.
    for mesh in root.findall("asset/mesh"):
        if mesh.get("name", "").startswith("robot0_head_"):
            mesh.set("inertia", "shell")
    return ET.tostring(root, encoding="unicode")


class LiberoGoal:
    def __init__(self, plugin, seed: int, state_index: int):
        # Resolve the selected project's own codecs and backend alongside its
        # validated entry point. No external/ path or second registry.
        package = type(plugin).__module__.rpartition(".")[0]
        api = import_module(package)
        self._map = import_module(".observations", package).map_observation
        self._actions = import_module(".actions", package)
        backend = import_module(".environment", package).PinnedLiberoBackend()
        self.robots = tuple(label for label, key in _ARMS.items() if key in ROBOT_CLASS_MAPPING)
        self.settings = api.LiberoAdapterSettings(
            suite_names=("LIBERO-Goal",), base_seed=seed,
            observation_profile=api.LiberoObservationProfile.NATIVE_OFT,
        )
        self.capabilities = plugin.describe_capabilities(self.settings)
        primary = replace(self.settings, observation_profile=api.LiberoObservationProfile.PRIMARY_RGB)
        self.observations = {s.observation_profile.value: (s, plugin.describe_capabilities(s))
                             for s in (self.settings, primary)}
        self.observation_profile = self.settings.observation_profile.value
        task = next(item for item in backend.discover_suite("LIBERO-Goal")
                    if item.bddl_file == "put_the_bowl_on_the_plate.bddl")
        if not 0 <= state_index < len(task.initial_states):
            raise ValueError(f"Select an initial state in 0..{len(task.initial_states) - 1}")
        self.identity = {
            "workspace": "libero://libero_goal/put_the_bowl_on_the_plate",
            "robot": "Mounted Panda", "controller": "OSC_POSE", "initial_state": state_index,
            "mujoco": mj.__version__, "libero_commit": self.capabilities.metadata["libero_commit"],
            "version": self.capabilities.component_version,
        }
        root = Path(backend._get_libero_path("assets"))
        self.files = {name: root / folder / name / f"{name}.xml"
                      for folder, names in _ASSETS.items() for name in names}
        self.assets = tuple(name for name, file in self.files.items() if file.is_file()) + tuple(_SHAPES)
        self.camera = (231., -35., 1.65)
        self.extra = {}
        # A rule can outlive a deletion or snapshot restore. Never recycle
        # an instance ID for a different object in the same session.
        self._next_instance = {}
        self.env = backend.create_environment(task, self.settings)
        try:
            self._actions.validate_runtime_action_spec(self.env.env.action_spec, self.capabilities.action_spec)
            self.env.env.ignore_done = True  # Free-form missions own the horizon.
            self.env.env.set_xml_processor(_viewport_xml)
            self.env.env.reset()
            # reset_from_xml_string always recompiles the model. The robot,
            # sensor names and native object indices stay fixed, so reuse
            # robosuite's existing sensor callbacks across these edits.
            self.env.env.hard_reset = False
            self.raw = self.env.set_init_state(task.initial_states[state_index])
            for _ in range(self.settings.initialization_settling_steps):
                self.advance(self._actions.settling_action())
            self.sample_sensors()
            self.base = {name: obj.category_name for name, obj in self.env.env.objects_dict.items()}
            self.xml = self.env.env.model.get_xml()
            # LIBERO randomizes fixed fixture poses on reset outside qpos.
            self.fixtures = {obj.root_body: (self.model.body(obj.root_body).pos.copy(),
                                             self.model.body(obj.root_body).quat.copy())
                             for obj in self.env.env.fixtures_dict.values()}
        except BaseException:
            self.close()
            raise

    @property
    def model(self):
        return self.env.sim.model._model

    @property
    def data(self):
        return self.env.sim.data._data

    @property
    def robot(self):
        return self.env.robots[0]

    def close(self):
        self.env.close()

    def observe(self, step, instruction, timestamp_ns):
        self.sample_sensors()
        settings, _ = self.observations[self.observation_profile]
        return self._map(self.raw, settings, step, instruction, timestamp_ns)

    def sample_sensors(self):
        if getattr(self, "_sampled", None) is self.raw:
            return
        if "agentview_image" not in self.raw:
            # Sample fresh sensors for every prediction, even after a flush.
            self.raw = self.env.env._get_observations(force_update=True)
        self.images = tuple(self.raw[f"{name}_image"][::-1, ::-1] for name in self.settings.camera_names)
        self._sampled = self.raw

    def advance(self, action):
        command = self._actions.validate_action(action, self.capabilities.action_spec)
        for name in self.settings.camera_names:
            self.env.env.modify_observable(f"{name}_image", "enabled", False)
        try:
            self.raw, *_ = self.env.step(command)
        finally:
            for name in self.settings.camera_names:
                self.env.env.modify_observable(f"{name}_image", "enabled", True)

    def goal_options(self):
        objects = self.base | self.extra
        native = self.env.env
        drawers, surfaces = [], []
        for name, site in native.object_sites_dict.items():
            fixture = native.fixtures_dict.get(site.parent_name)
            if fixture is None or site.site_type != "box":
                continue
            if site.joints and callable(getattr(fixture, "is_open", None)):
                drawers.append(name)
            elif not site.joints:
                surfaces.append(name)
        return {"objects": list(objects), "drawers": drawers, "surfaces": surfaces,
                "containers": [name for name, asset in objects.items() if asset in _CONTAINERS] + drawers}

    def _touching(self, first, second):
        for contact in self.data.contact:
            a, b = self.model.geom_bodyid[contact.geom]
            if contact.dist <= 0 and ((first == a and second == b) or (first == b and second == a)):
                return True
        return False

    def _bounds(self, body, origin=0., rotation=None):
        # Use the collision envelope because scanned assets have offset origins.
        indices = np.flatnonzero((self.model.geom_bodyid == body) & (self.model.geom_contype != 0))
        boxes = self.model.geom_aabb[indices]
        local = self.data.geom_xmat[indices].reshape(-1, 3, 3)
        centers = self.data.geom_xpos[indices] - origin
        if rotation is not None:
            local = rotation.T @ local
            centers = centers @ rotation
        centers += (local @ boxes[:, :3, None]).squeeze(-1)
        radii = (abs(local) @ boxes[:, 3:, None]).squeeze(-1)
        # A rotating sphere has constant extent. Rotating its enclosing box
        # would move its apparent bottom through the table or vessel floor.
        types = self.model.geom_type[indices]
        spheres = types == mj.mjtGeom.mjGEOM_SPHERE
        radii[spheres] = self.model.geom_size[indices[spheres], :1]
        cylinders = types == mj.mjtGeom.mjGEOM_CYLINDER
        if cylinders.any():
            axis = abs(local[cylinders, :, 2])
            sizes = self.model.geom_size[indices[cylinders]]
            radii[cylinders] = sizes[:, :1] * np.sqrt(np.maximum(0., 1 - axis**2)) + sizes[:, 1:2] * axis
        return (centers - radii).min(axis=0), (centers + radii).max(axis=0)

    def _inside_vessel(self, subject, body):
        # Approximate the opening in vessel coordinates, including when tilted.
        # A supporting plate can have its center above the bowl's bottom.
        origin, rotation = self.data.xpos[body], self.data.xmat[body].reshape(3, 3)
        low, high = self._bounds(body, origin, rotation)
        base, _ = self._bounds(subject, origin, rotation)
        point = (self.data.xipos[subject] - origin) @ rotation
        offset = (point - (high + low) / 2) / ((high - low) / 2)
        return bool(base[2] > low[2] and abs(offset[2]) < 1 and np.linalg.norm(offset[:2]) < 1)

    def measure(self, rule):
        predicate, name = rule["predicate"], rule["object"]
        if predicate == "open":
            return bool(self.env.env._eval_predicate(["open", name]))
        body = self._body(name)
        if predicate == "lifted":
            return max(0., self._bottom(body) - _TABLE_HEIGHT) * 100
        center = self.data.xipos[body]
        target = rule["target"]
        if target in self.env.env.object_sites_dict:
            site = self.model.site(target)
            position = (center - self.data.site_xpos[site.id]) @ self.data.site_xmat[site.id].reshape(3, 3)
            if predicate == "inside":
                return bool(np.all(abs(position) < site.size))
            return (self._touching(body, self.model.site_bodyid[site.id])
                    and position[2] > 0 and np.all(abs(position[:2]) < site.size[:2]))
        other = self._body(target)
        if predicate == "inside":
            return self._inside_vessel(body, other)
        if predicate == "distance":
            return float(np.linalg.norm(center - self.data.xipos[other]) * 100)
        if predicate == "touching":
            return self._touching(body, other)
        if predicate == "on":
            # Apply LIBERO's contact and 3 cm alignment test to any pair,
            # including composed bodies absent from the BDDL object registry.
            delta = self.data.xpos[body] - self.data.xpos[other]
            return delta[2] >= 0 and np.linalg.norm(delta[:2]) < .03 and self._touching(body, other)
        raise ValueError("Unknown scene condition")

    def scene(self):
        objects = []
        for name, asset in (self.base | self.extra).items():
            q = self.data.joint(name + "_joint0").qpos
            objects.append({"id": name, "asset": asset, "pose": q[[0, 1, 2, 4, 5, 6, 3]].tolist(),
                            "removable": name in self.extra})
        return {"schema_version": "ovlab.scene/v0-draft", **self.identity, "objects": objects,
                "eef_position": self.raw["robot0_eef_pos"].tolist(),
                "fixtures": [{"id": name, "pose": [*pos.tolist(), *quat[[1, 2, 3, 0]].tolist()]}
                             for name, (pos, quat) in self.fixtures.items()]}

    def capture(self):
        state = np.empty(mj.mj_stateSize(self.model, _STATE))
        mj.mj_getState(self.model, self.data, state, _STATE)
        return {"integration": state, "robot": np.array(self.identity["robot"]),
                "gripper": self.robot.gripper.current_action.copy(),
                "timestep": np.array(self.env.env.timestep),
                "extras": np.array(list(self.extra.items()), dtype=str).reshape(-1, 2)}

    def restore(self, state):
        robot = str(state["robot"])
        extra = dict(state["extras"].tolist())
        if robot != self.identity["robot"]:
            self._load_arm(robot, extra)
        elif list(extra.items()) != list(self.extra.items()):
            self._compile(extra)
        mj.mj_setState(self.model, self.data, state["integration"], _STATE)
        self._refresh(int(state["timestep"]), state["gripper"])

    def _load_arm(self, name, extra):
        # LIBERO's tabletop constructor prefixes every name with "Mounted".
        # Select a registered robosuite arm on its native hard reset, without
        # registering aliases or changing the benchmark's global classes.
        if name not in self.robots:
            raise ValueError("Unknown robot")
        native = self.env.env
        native.robot_names[0] = _ARMS[name]
        native.robot_configs[0]["gripper_type"] = "PandaGripper"
        # Include additions in the same compile as the replacement robot.
        native.set_xml_processor(lambda xml: _viewport_xml(self._compose(xml, extra)))
        native.hard_reset = True
        try:
            native.reset()
        finally:
            native.set_xml_processor(_viewport_xml)
            native.hard_reset = False
        self._actions.validate_runtime_action_spec(native.action_spec, self.capabilities.action_spec)
        self.xml = native.model.get_xml()
        self.extra = dict(extra)
        self.identity = {**self.identity, "robot": name}
        self._place_fixtures()

    def select_robot(self, name):
        if name not in self.robots:
            raise ValueError("Unknown robot")
        if name == self.identity["robot"]:
            return
        before = self.capture()
        # Transfer only the scene. Each arm starts from its own joint angles.
        joints = self._joints()
        try:
            self._load_arm(name, self.extra)
            self._apply_joints({key: value for key, value in joints.items()
                                if not key.startswith(("robot0_", "gripper0_"))})
            self.data.time = int(before["timestep"]) * self.env.env.control_timestep
            self._refresh(int(before["timestep"]), self.robot.gripper.current_action)
        except Exception:
            self._load_arm(str(before["robot"]), dict(before["extras"].tolist()))
            self.restore(before)
            raise

    def _refresh(self, timestep, gripper):
        native = self.env.env
        native.timestep = timestep
        native.cur_time = timestep * native.control_timestep
        self.robot.gripper.current_action = gripper.copy()
        self.robot.controller.update(force=True)
        self.robot.controller.reset_goal()
        native._post_process()
        self.raw = native._get_observations(force_update=True)
        self.sample_sensors()

    def _compose(self, xml, extra):
        # Keep the native BDDL workspace, controller and sensors. Only append
        # vetted MJCF bodies. The client never supplies XML or filesystem paths.
        root = ET.fromstring(xml)
        for name, asset in extra.items():
            if asset in _SHAPES:
                constructor, size, rgba = _SHAPES[asset]
                obj = constructor(name=name, size=size, rgba=rgba, density=500)
            else:
                obj = MujocoXMLObject(str(self.files[asset]), name=name,
                                      joints=[{"type": "free", "damping": "0.0005"}],
                                      obj_type="all", duplicate_collision_geoms=False)
            root.find("asset").extend(obj.asset)
            root.find("worldbody").append(obj.get_obj())
        return ET.tostring(root, encoding="unicode")

    def _compile(self, extra):
        self.env.reset_from_xml_string(self._compose(self.xml, extra))
        self.extra = dict(extra)
        self._place_fixtures()

    def _place_fixtures(self):
        for name, (pos, quat) in self.fixtures.items():
            body = self.model.body(name)
            body.pos[:], body.quat[:] = pos, quat

    def _joints(self):
        return {self.model.joint(i).name: (self.data.joint(i).qpos.copy(), self.data.joint(i).qvel.copy())
                for i in range(self.model.njnt)}

    def _apply_joints(self, joints):
        for i in range(self.model.njnt):
            joint = self.model.joint(i).name
            if joint in joints:
                self.data.joint(i).qpos[:], self.data.joint(i).qvel[:] = joints[joint]

    def _rebuild(self, extra):
        joints = self._joints()
        time, ctrl = self.data.time, self.data.ctrl.copy()
        self._compile(extra)
        self.data.time, self.data.ctrl[:] = time, ctrl
        self._apply_joints(joints)

    def _body(self, name):
        return self.model.joint(name + "_joint0").bodyid[0]

    def _bottom(self, body_id):
        low, _ = self._bounds(body_id)
        return float(low[2])

    def _coordinates(self, command):
        if "u" in command:
            x, y = self._table_point(coordinate(command["u"], 0, 1), coordinate(command.get("v"), 0, 1))
        else:
            x, y = command.get("x"), command.get("y")
        x, y = coordinate(x, -0.42, 0.42), coordinate(y, -0.50, 0.50)
        # Some scanned objects have their joint origin below the first collision surface.
        z = coordinate(command["z"], 0.7, 1.65) if "z" in command else 0.90
        return np.array([x, y, z])

    def _position(self, name, command, position):
        body_id = self._body(name)
        joint = self.data.joint(name + "_joint0")
        if "axis" in command or "degrees" in command:
            axis = command.get("axis")
            if axis not in ("x", "y", "z"):
                raise ValueError("Choose a rotation axis X, Y or Z")
            angle = np.deg2rad(coordinate(command.get("degrees"), -360, 360))
            delta = np.empty(4)
            mj.mju_axisAngle2Quat(delta, np.eye(3)["xyz".index(axis)], angle)
            # Keep the center of mass fixed even for assets with an off-center joint.
            offset = self.data.xipos[body_id] - joint.qpos[:3]
            mj.mju_mulQuat(joint.qpos[3:], delta, joint.qpos[3:].copy())
            mj.mju_normalize4(joint.qpos[3:])
            rotated = np.empty(3)
            mj.mju_rotVecQuat(rotated, self.model.body_ipos[body_id], joint.qpos[3:])
            position += offset - rotated
            coordinate(float(position[0]), -0.42, 0.42)
            coordinate(float(position[1]), -0.50, 0.50)
        joint.qpos[:3] = position
        joint.qvel[:] = 0
        mj.mj_forward(self.model, self.data)
        lift = _TABLE_HEIGHT + .001 - self._bottom(body_id)
        if "z" not in command or lift > 0:
            joint.qpos[2] += lift
        coordinate(float(joint.qpos[2]), 0.7, 1.65)
        mj.mj_forward(self.model, self.data)
        if any(c.dist < -0.001 and body_id in self.model.geom_bodyid[c.geom] for c in self.data.contact):
            raise ValueError("Object overlaps another body. Choose a free spot on the table.")

    def preview(self, command):
        """Render a temporary pose without touching sensors, snapshots or the controller."""
        name = command.get("id")
        if not isinstance(name, str) or name not in (self.base | self.extra):
            raise ValueError("Select a scene object")
        before = np.empty(mj.mj_stateSize(self.model, _STATE))
        mj.mj_getState(self.model, self.data, before, _STATE)
        try:
            self._position(name, command, self._coordinates(command))
            frames, _ = self.render(())
            return frames[0], self.data.xipos[self._body(name)].tolist()
        finally:
            mj.mj_setState(self.model, self.data, before, _STATE)
            mj.mj_forward(self.model, self.data)

    def edit(self, operation, command):
        name = command.get("id")
        extra = dict(self.extra)
        if operation == "scene.add":
            asset = command.get("asset")
            if asset not in self.assets or len(extra) >= 12:
                raise ValueError("Select an available asset (up to 12 additions)")
            index = self._next_instance.get(asset, 1)
            while f"{asset}_{index}" in self.base or f"{asset}_{index}" in extra:
                index += 1
            name = f"{asset}_{index}"
            extra[name] = asset
        elif not isinstance(name, str) or name not in (self.base | extra):
            raise ValueError("Select a scene object")
        elif operation == "scene.remove":
            if name not in extra:
                raise ValueError("The original LIBERO task requires this object")
            del extra[name]
        # A rebuild replaces the render context. Resolve the drop ray in the old view.
        if operation != "scene.remove":
            position = self._coordinates(command)
        before = self.capture()
        try:
            if extra != self.extra:
                self._rebuild(extra)
            if operation != "scene.remove":
                self._position(name, command, position)
            self._refresh(int(before["timestep"]), before["gripper"])
        except Exception:
            self.restore(before)
            raise
        if operation == "scene.add":
            self._next_instance[asset] = index + 1
        return None if operation == "scene.remove" else name

    def orbit(self, azimuth, elevation, distance):
        self.camera = (azimuth, elevation, distance)

    @property
    def _context(self):
        return self.env.sim._render_context_offscreen

    def pick(self, x, y):
        context = self._context
        # A policy sample may have just rendered a wrist view into the shared
        # context while the operator still sees the free camera.
        if context.cam.type != mj.mjtCamera.mjCAMERA_FREE:
            self.render(())
        ids = [np.zeros(1, np.int32) for _ in range(3)]
        body = mj.mjv_select(self.model, self.data, context.vopt, _WIDTH / _HEIGHT, x, 1 - y,
                             context.scn, np.zeros(3), *ids)
        return next((name for name in (self.base | self.extra)
                     if self.model.joint(name + "_joint0").bodyid[0] == body), None)

    def _basis(self):
        cam = mj.mjv_averageCamera(*self._context.scn.camera)
        scale = (cam.frustum_top - cam.frustum_bottom) / cam.frustum_near
        return (cam.pos.copy(), cam.forward.copy(), np.cross(cam.forward, cam.up) * scale * _WIDTH / _HEIGHT,
                cam.up * scale)

    def view(self):
        eye, forward, right, up = self._viewport_basis if hasattr(self, "_viewport_basis") else self._basis()
        bodies = {name: self._body(name) for name in (self.base | self.extra)}
        return {"eye": eye.tolist(), "forward": forward.tolist(), "right": right.tolist(), "up": up.tolist(),
                "centers": {name: self.data.xipos[body].tolist() for name, body in bodies.items()},
                "grounded": [name for name, body in bodies.items() if self._bottom(body) <= 0.904],
                "azimuth": self.camera[0], "elevation": self.camera[1], "distance": self.camera[2]}

    def _table_point(self, x, y):
        eye, forward, right, up = self._basis()
        ray = forward + (x - 0.5) * right + (0.5 - y) * up
        if ray[2] >= -1e-6:
            raise ValueError("Point outside the table")
        point = eye + ray * ((0.90 - eye[2]) / ray[2])
        return float(point[0]), float(point[1])

    def _trajectory(self, actions):
        if not len(actions):
            return []
        eye, forward, right, up = self._basis()
        scale = self.robot.controller.output_max[:3]
        delta = np.vstack([np.zeros(3), actions[:, :3] * scale])
        offset = self.raw["robot0_eef_pos"] + np.cumsum(delta, axis=0) - eye
        depth = offset @ forward
        if (depth <= 0).any():
            return []
        x = (offset @ right) / (depth * (right @ right))
        y = (offset @ up) / (depth * (up @ up))
        return np.column_stack([0.5 + x, 0.5 - y]).tolist()

    def render(self, actions):
        cam = self._context.cam
        cam.type = mj.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [-0.10, 0, 1.09]
        cam.azimuth, cam.elevation, cam.distance = self.camera
        # Disable costly preview effects only for the free camera. Always
        # restore the native render settings before sampling policy sensors.
        flags = self._context.scn.flags
        saved = flags.copy()
        try:
            flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
            flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
            viewport = self.env.sim.render(width=_WIDTH, height=_HEIGHT)[::-1]
        finally:
            flags[:] = saved
        self._viewport_basis = self._basis()
        return (viewport, *self.images), self._trajectory(actions)
