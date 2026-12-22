"""Opt-in native Playground probe. Run from the repository root with EGL and LIBERO."""

from contextlib import closing
from pathlib import Path

import mujoco as mj
import numpy as np

from ovlab_benchctl.extensions import ExtensionCatalog
from ovlab_benchmarks import BenchmarkPlugin
from ovlab_core.contracts import StepId
from ovlab_playground import criteria
from ovlab_playground.libero_goal import LiberoGoal
from ovlab_playground.mission import task_instruction, user_instruction


def compare(name, expected, actual):
    print(f"{name} max absolute difference {np.max(np.abs(expected - actual)):.3g}")
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)


def check_recompile(sim, snapshot):
    # Share initial conditions and hold controls constant. This isolates XML
    # transfer and integration from the much larger controller parity question.
    model = mj.MjSpec.from_string(sim.xml).compile()
    data = mj.MjData(model)
    for name, (position, quaternion) in sim.fixtures.items():
        body = model.body(name)
        body.pos[:], body.quat[:] = position, quaternion
    mj.mj_setState(model, data, snapshot["integration"], mj.mjtState.mjSTATE_INTEGRATION)
    mj.mj_forward(model, data)
    mj.mj_forward(sim.model, sim.data)
    compare("Body positions", sim.data.xpos, data.xpos)
    compare("Camera positions", sim.data.cam_xpos, data.cam_xpos)
    for _ in range(25):
        mj.mj_step(model, data)
        mj.mj_step(sim.model, sim.data)
    compare("Joint positions after 25 substeps", sim.data.qpos, data.qpos)
    sim.restore(snapshot)


def check_editor(sim, snapshot):
    assert len(sim.assets) == 13
    # Compile the complete allow-list together to catch duplicate body,
    # material and mesh names, including conflicts with native task assets.
    additions = {f"{asset}_2": asset for asset in sim.assets}
    sim._rebuild(additions)
    for name in additions:
        assert sim.model.joint(name + "_joint0").qposadr[0] >= 0
    sim.restore(snapshot)
    np.testing.assert_array_equal(sim.capture()["integration"], snapshot["integration"])

    objects = sim.scene()["objects"]
    x, y = objects[0]["pose"][:2]
    try:
        sim.edit("scene.update", {"id": objects[1]["id"], "x": x, "y": y})
    except ValueError as exc:
        assert "overlaps" in str(exc)
    else:
        raise AssertionError("Overlapping placement accepted")
    np.testing.assert_array_equal(sim.capture()["integration"], snapshot["integration"])
    frames, _ = sim.render(np.empty((0, 7)))
    assert [frame.shape for frame in frames] == [(500, 800, 3), (256, 256, 3), (256, 256, 3)]
    print("Asset compilation, restore, collision rollback and rendering passed")


def check_transforms(sim, snapshot):
    item = next(o for o in sim.scene()["objects"] if o["asset"] == "wine_bottle")
    name = item["id"]
    x, y = .2, .28
    offset = np.array(sim.view()["centers"][name]) - item["pose"][:3]
    command = {"id": name, "x": x, "y": y, "z": 1.15, "axis": "x", "degrees": 90}
    sensors = sim.images
    before = sim.capture()
    frame, center = sim.preview(command)
    assert frame.shape == (500, 800, 3) and sim.images is sensors
    np.testing.assert_array_equal(sim.capture()["integration"], before["integration"])
    np.testing.assert_allclose(center, [x, y, 1.15] + offset, atol=1e-8)
    sim.edit("scene.update", command)
    np.testing.assert_allclose(sim.view()["centers"][name], center, atol=1e-8)
    assert name not in sim.view()["grounded"]
    for axis in ("y", "z"):
        q = sim.data.joint(name + "_joint0").qpos.copy()
        sim.edit("scene.update", {"id": name, "x": q[0].item(), "y": q[1].item(), "z": q[2].item(),
                                  "axis": axis, "degrees": -45})
        actual = sim.data.joint(name + "_joint0").qpos
        assert not np.allclose(q[3:], actual[3:])
        np.testing.assert_allclose(np.linalg.norm(actual[3:]), 1, atol=1e-12)
        np.testing.assert_allclose(sim.view()["centers"][name], center, atol=1e-8)
    sim.restore(snapshot)
    other = next(o for o in sim.scene()["objects"] if o["asset"] == "akita_black_bowl")
    for overrides in ({"degrees": float("nan")}, {"axis": "w"}, {"z": 2.5},
                      {"x": other["pose"][0], "y": other["pose"][1], "degrees": 0, "z": .9}):
        try:
            sim.preview({**command, **overrides})
        except ValueError:
            pass
        else:
            raise AssertionError(f"Invalid transform accepted {overrides}")
        np.testing.assert_array_equal(sim.capture()["integration"], snapshot["integration"])
    print("Gizmo preview, rotation, height, collision checks and rollback passed")


def check_criteria(sim, snapshot):
    def met(subject, predicate, **fields):
        condition = {"object": subject, "predicate": predicate, **fields}
        goal = criteria.validate({"match": "all", "conditions": [condition]}, sim.goal_options())
        return criteria.evaluate(goal, sim.measure)["met"]

    drawers = sim.goal_options()["drawers"]
    assert len(drawers) == 3
    for drawer in drawers:
        assert not met(drawer, "open")
        joint = sim.env.env.object_sites_dict[drawer].joints[0]
        sim.data.joint(joint).qpos[:] = -0.15
        mj.mj_forward(sim.model, sim.data)
        assert met(drawer, "open")
        sim.restore(snapshot)
        assert not met(drawer, "open")

    plate = sim.edit("scene.add", {"asset": "plate", "x": .29, "y": 0})
    bowl = sim.edit("scene.add", {"asset": "akita_black_bowl", "x": .29, "y": 0, "z": 1.05})
    assert not met(bowl, "on", target=plate)
    assert met(bowl, "lifted", cm=12)
    assert not met(bowl, "distance", target=plate, cm=5)
    for _ in range(20):
        sim.advance(np.zeros(7, np.float32))
    assert met(bowl, "on", target=plate)
    assert not met(bowl, "on", target="plate_1")
    assert met(bowl, "touching", target=plate)
    assert met(bowl, "distance", target=plate, cm=5)
    assert not met(plate, "inside", target=bowl)
    sphere = sim.edit("scene.add", {"asset": "sphere", "x": .29, "y": 0, "z": 1.06})
    assert not met(sphere, "inside", target=bowl)
    for _ in range(15):
        sim.advance(np.zeros(7, np.float32))
    assert met(sphere, "inside", target=bowl)
    assert not any(met(bowl, "on", target=site) for site in sim.goal_options()["surfaces"])
    sim.restore(snapshot)
    assert bowl not in sim.goal_options()["objects"] and bowl not in sim.goal_options()["containers"]
    print("Scene criteria on composed assets and all drawer joints passed")


def check_task(sim, snapshot):
    instruction = task_instruction(user_instruction("probe", "Move the gripper"))
    sim.advance(np.array([0.1, 0, 0, 0, 0, 0, -1], dtype=np.float32))
    observation = sim.observe(StepId("probe:step:1"), instruction, instruction.timestamp_ns)
    assert len(observation.images) == 2
    assert observation.proprioception[0].values.shape == (8,)
    frames, _ = sim.render(np.empty((0, 7)))
    for frame, sensor in zip(frames[1:], observation.images):
        np.testing.assert_array_equal(frame, sensor.data)
    print("Native predicates and policy inputs passed")


def check_arms(sim, snapshot):
    sim.restore(snapshot)
    sim.edit("scene.add", {"asset": "plate", "x": 0.3, "y": 0.0})
    objects = sim.scene()["objects"]
    for arm in ("Sawyer", "KUKA iiwa", "Mounted Panda"):
        sim.select_robot(arm)
        assert sim.scene()["robot"] == arm and sim.scene()["objects"] == objects
        before = sim.capture()
        sim.advance(np.zeros(7, dtype=np.float32))
        sim.sample_sensors()
        assert np.isfinite(sim.data.qpos).all()
        assert len(sim.images) == 2
        sim.restore(before)
    sim.restore(snapshot)
    np.testing.assert_array_equal(sim.capture()["integration"], snapshot["integration"])
    print("Arm switching and recovery of the original Panda state passed")


if __name__ == "__main__":
    catalog = ExtensionCatalog(Path.cwd(), offline=True)
    plugin = catalog.load_provider("plugin:benchmark:libero/libero", expected_kind="benchmark",
                                   contract=BenchmarkPlugin)
    with closing(LiberoGoal(plugin, seed=0, state_index=0)) as simulator:
        initial = simulator.capture()
        check_recompile(simulator, initial)
        check_editor(simulator, initial)
        check_transforms(simulator, initial)
        check_criteria(simulator, initial)
        check_task(simulator, initial)
        check_arms(simulator, initial)
