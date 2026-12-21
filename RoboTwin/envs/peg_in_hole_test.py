"""CPU tests using the actual PhysX CAD collisions and Panthera URDF.

Run from RoboTwin with its Python and append fluxvla site-packages to sys.path
before importing pytest. The analytical planner below exercises physics and
the two-pass protocol. It does not validate CuRobo's GPU trajectory optimizer.
"""

from copy import deepcopy
import importlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import sapien
from transforms3d.quaternions import axangle2quat, mat2quat, qmult, quat2mat
import trimesh
import yaml

from . import _base_task as base
from .peg_in_hole import (
    CARRY_CLEARANCE, HOLE_HEIGHT, WRIST_OFFSET,
    _PegInsertionContactGuard, _tilt_deg, _upright_pose, peg_in_hole, sample_layout,
)
from .robot.robot import Robot
from .robot.planner import CuroboPlanner
from .robot.trajectory import rest_to_rest_path
from .utils import UnStableError, create_actor, create_table
from description.utils.generate_episode_instructions import generate_episode_descriptions


ROOT = Path(__file__).resolve().parents[1]
EMBODIMENT = ROOT / "assets/embodiments/panthera-6dof"
create_module = importlib.import_module("envs.utils.create_actor")


def _cpu_ik(pose):
    """Closed-form vertical tool IK, checked against URDF forward kinematics."""
    x, y, z = pose.p
    y += 0.45
    theta = np.arctan2(-x, y)
    # Subtract the net radial wrist offsets at a vertical tool orientation.
    r = np.hypot(x, y) - (0.018199 + 0.036319 - 0.039)
    h = z - 0.75 - 0.1114 + (0.07 + 0.02345 + 0.165)
    length = np.hypot(0.23, 0.06)
    a = np.arccos(np.clip((r*r + h*h - 0.26**2 - length**2) / (0.52*length), -1, 1))
    q2 = np.pi - np.arctan2(h, r) - np.arctan2(length*np.sin(a), 0.26 + length*np.cos(a))
    q3 = np.pi - np.arctan2(0.06, 0.23) - a
    jaw = quat2mat(pose.q)[:, 1]
    roll = (theta + np.pi - np.arctan2(jaw[1], jaw[0]) + np.pi) % (2*np.pi) - np.pi
    return np.array([theta, q2, q3, q2 - q3 - np.pi/2, 0, roll])


def _cpu_plan(start, pose, **kwargs):
    q = _cpu_ik(pose)
    if np.any(q < [-2.4, 0, 0, -1.6, -1.7, -2.5]) or np.any(q > [2.4, 3.2, 4, 1.6, 1.7, 2.5]):
        return {"status": "Fail"}
    position, velocity = rest_to_rest_path(start[:6], q, np.full(6, 1.1), np.full(6, 1.2))
    return dict(status="Success", position=position, velocity=velocity)


@pytest.fixture(autouse=True)
def _working_directory(monkeypatch):
    monkeypatch.chdir(ROOT)


@pytest.fixture
def cpu_scene(monkeypatch):
    # PhysX remains real. Skip graphics components on machines without Vulkan.
    monkeypatch.setattr(sapien.ActorBuilder, "add_visual_from_file", lambda *a, **kw: None)
    scene = sapien.Scene([sapien.physx.PhysxCpuSystem()])
    scene.set_timestep(1/250)
    scene.default_physical_material = scene.create_physical_material(0.5, 0.5, 0)
    return scene


@pytest.fixture(scope="module")
def cpu_urdf(tmp_path_factory):
    root = ET.parse(EMBODIMENT / "panthera_6dof.urdf")
    for link in root.findall("link"):
        for visual in link.findall("visual"):
            link.remove(visual)
        for mesh in link.findall("collision/geometry/mesh"):
            mesh.set("filename", str(EMBODIMENT / mesh.get("filename")))
    filename = tmp_path_factory.mktemp("peg_urdf") / "panthera.urdf"
    root.write(filename)
    return filename


@pytest.fixture
def task_factory(cpu_scene, cpu_urdf, monkeypatch):
    def make(seed=0):
        np.random.seed(seed)
        task = peg_in_hole()
        task.scene = cpu_scene
        task._physics_step_observers = []
        task.need_plan = task.single_arm_mode = task.plan_success = True
        task.left_cnt = 0
        task.left_joint_path = []
        task.right_joint_path = []
        task.save_freq = None
        task.render_freq = 0
        task.table_z_bias = 0
        task.color_jitter = False
        task.prohibited_area = []
        task.info = {}
        builder = cpu_scene.create_actor_builder()
        builder.add_box_collision(half_size=[0.6, 0.35, 0.025])
        builder.set_initial_pose(sapien.Pose([0, 0, 0.715]))
        task.table = builder.build_static(name="table")
        args = yaml.safe_load((EMBODIMENT / "config.yml").read_text())
        args["urdf_path"] = str(cpu_urdf)
        task.robot = Robot(
            cpu_scene, arm_mode="single", left_embodiment_config=args, right_embodiment_config=args,
            left_robot_file=str(EMBODIMENT), right_robot_file=str(EMBODIMENT),
            dual_arm_embodied=False, single_arm_time_dilation=0.5,
        )
        task.robot.init_joints()
        task.robot.communication_flag = False
        task.robot.left_planner = CuroboPlanner.__new__(CuroboPlanner)
        task.robot.left_planner.plan_path = _cpu_plan
        task.robot.move_to_homestate()
        task.load_actors()
        task.move(task.open_gripper("left"))
        assert task.check_stable() == (True, [])
        return task
    return make


def test_import_does_not_initialize_cuda_or_read_clutter_catalog():
    code = (
        "import envs.peg_in_hole, sys, torch; "
        "assert 'curobo.wrap.reacher.motion_gen' not in sys.modules; "
        "assert not torch.cuda.is_initialized()"
    )
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True,
                   env={**os.environ, "MPLCONFIGDIR": "/tmp/peg_mpl"})


def test_assets_trackable_with_other_objects_ignored():
    for name in ("peg_in_hole_peg", "peg_in_hole_hole"):
        for path in (ROOT / "assets/objects" / name).rglob("*"):
            if path.is_file():
                result = subprocess.run(["git", "check-ignore", "--quiet", str(path)])
                assert result.returncode == 1
    for path in ("assets/background_texture", "assets/objects/unrelated/visual/base0.glb"):
        assert subprocess.run(["git", "check-ignore", "--quiet", path]).returncode == 0


def test_collision_meshes_and_drop_shoulder_stop(cpu_scene):
    hole = create_actor(cpu_scene, _upright_pose([0, 0], 0, 0.3),
                        "peg_in_hole_hole", is_static=True, convex=False)
    peg = create_actor(cpu_scene, _upright_pose([0.0003, -0.0002], 0.130, -0.7),
                       "peg_in_hole_peg", is_static=False, convex=True)
    peg.set_mass(0.06)
    body = peg.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
    hole_body = hole.actor.find_component_by_type(sapien.physx.PhysxRigidStaticComponent)
    assert len(body.get_collision_shapes()) == 2
    assert len(hole_body.get_collision_shapes()) == 1
    assert isinstance(hole_body.get_collision_shapes()[0], sapien.physx.PhysxCollisionShapeTriangleMesh)
    for b in (body, hole_body):
        for shape in b.get_collision_shapes():
            shape.contact_offset = 0.0005
            shape.rest_offset = 0
    for _ in range(1500):
        cpu_scene.step()
    assert peg.get_pose().p[2] == pytest.approx(0.030, abs=0.0002)
    assert _tilt_deg(peg.get_pose()) < 0.5
    assert body.mass == pytest.approx(0.06)
    assert any({b.entity.name for b in c.bodies} == {peg.get_name(), hole.get_name()}
               for c in cpu_scene.get_contacts())


def test_cpu_upright_stability_and_restored_damping(task_factory, monkeypatch):
    task = task_factory()
    assert _tilt_deg(task.peg.get_pose()) < 2
    original = task._peg_body.angular_damping
    assert task.check_stable() == (True, [])
    assert task._peg_body.angular_damping == original
    monkeypatch.setattr(base.Base_Task, "check_stable", lambda t: (_ for _ in ()).throw(RuntimeError("test")))
    with pytest.raises(RuntimeError):
        task.check_stable()
    assert task._peg_body.angular_damping == original


def _make_contact(names, separation=0.0, impulse=(0.0, 0.0, 0.0)):
    point = SimpleNamespace(separation=separation, impulse=np.array(impulse))
    return SimpleNamespace(
        bodies=[SimpleNamespace(entity=SimpleNamespace(name=n)) for n in names],
        points=[point],
    )


@pytest.mark.parametrize("bad_case", ["none", "xy", "tilt", "shallow", "too_deep", "table", "no_hole", "closed", "home"])
def test_success_boundaries(bad_case):
    task = peg_in_hole()
    task.info = {}
    xyz, q = [0, 0, 0.03], _upright_pose([0, 0], 0, 0).q
    if bad_case == "xy":
        xyz[0] = 0.00301
    if bad_case == "tilt":
        q = qmult(axangle2quat([1, 0, 0], np.deg2rad(5.01)), q)
    if bad_case == "shallow":
        xyz[2] = 0.03601
    if bad_case == "too_deep":
        xyz[2] = 0.02599
    task.peg = SimpleNamespace(get_pose=lambda: sapien.Pose(xyz, q), get_name=lambda: "peg")
    task.hole = SimpleNamespace(get_pose=lambda: sapien.Pose(), get_name=lambda: "hole")
    task.table = SimpleNamespace(get_name=lambda: "table")
    contacts = []
    if bad_case != "no_hole":
        contacts.append(_make_contact(("peg", "hole"), separation=0.0))
    if bad_case == "table":
        contacts.append(_make_contact(("peg", "table"), separation=0.0))
    task.scene = SimpleNamespace(get_contacts=lambda: contacts)
    task.robot = SimpleNamespace(is_left_gripper_open=lambda: bad_case != "closed")
    task._at_home = lambda: bad_case != "home"
    result = task.check_success()
    assert type(result) is bool
    assert result == (bad_case == "none")
    assert set(task.info) == {"final_xy_error_m", "final_tilt_deg", "final_seated_dz_m"}


def test_success_ignores_speculative_contacts_and_guards_missing_info():
    task = peg_in_hole()
    q = _upright_pose([0, 0], 0, 0).q
    task.peg = SimpleNamespace(get_pose=lambda: sapien.Pose([0, 0, 0.03], q), get_name=lambda: "peg")
    task.hole = SimpleNamespace(get_pose=lambda: sapien.Pose(), get_name=lambda: "hole")
    task.table = SimpleNamespace(get_name=lambda: "table")
    task.robot = SimpleNamespace(is_left_gripper_open=lambda: True)
    task._at_home = lambda: True

    # Real hole contact + speculative table contact should pass, even without task.info.
    contacts = [
        _make_contact(("peg", "hole"), separation=0.0),
        _make_contact(("peg", "table"), separation=0.0004, impulse=(0.0, 0.0, 0.0)),
    ]
    task.scene = SimpleNamespace(get_contacts=lambda: contacts)
    assert task.check_success() is True

    # Speculative-only hole contact must not pass.
    contacts = [_make_contact(("peg", "hole"), separation=0.0004, impulse=(0.0, 0.0, 0.0))]
    task.scene = SimpleNamespace(get_contacts=lambda: contacts)
    assert task.check_success() is False


def test_check_stable_rejects_height_offset_and_speculative_table(monkeypatch):
    task = peg_in_hole()
    task._peg_body = SimpleNamespace(angular_damping=0.5)
    task.hole = SimpleNamespace(get_pose=lambda: sapien.Pose([0, 0, 0.74]), get_name=lambda: "hole")
    task.table = SimpleNamespace(get_name=lambda: "table")
    monkeypatch.setattr(base.Base_Task, "check_stable", lambda self: (True, []))

    # Peg floating 4 mm above table should fail even with physical table contact.
    task.peg = SimpleNamespace(get_pose=lambda: _upright_pose([0, 0], 0.744, 0), get_name=lambda: "peg")
    task.scene = SimpleNamespace(get_contacts=lambda: [_make_contact(("peg", "table"), separation=0.0)])
    assert task.check_stable() == (False, ["peg"])

    # Peg at table height but only speculative table contact should fail.
    task.peg = SimpleNamespace(get_pose=lambda: _upright_pose([0, 0], 0.740, 0), get_name=lambda: "peg")
    task.scene = SimpleNamespace(get_contacts=lambda: [_make_contact(("peg", "table"), separation=0.0004)])
    assert task.check_stable() == (False, ["peg"])


def _mock_guard(phase, names, separation=0, impulse=(0, 0, 0)):
    point = SimpleNamespace(separation=separation, impulse=np.array(impulse))
    contact = SimpleNamespace(bodies=[SimpleNamespace(entity=SimpleNamespace(name=n)) for n in names],
                              points=[point])
    task = SimpleNamespace(
        peg=SimpleNamespace(get_name=lambda: "peg", get_pose=lambda: sapien.Pose()),
        hole=SimpleNamespace(get_name=lambda: "hole"), table=SimpleNamespace(get_name=lambda: "table"),
        robot=SimpleNamespace(left_entity=SimpleNamespace(
            get_links=lambda: [SimpleNamespace(get_name=lambda n=n: n) for n in ("link6", "gripper_L_link", "gripper_R_link")]
        )), scene=SimpleNamespace(get_contacts=lambda: [contact]), _transfer_phase=phase,
    )
    return task, _PegInsertionContactGuard(task)


@pytest.mark.parametrize("phase", ["pre_grasp", "grasp", "lift", "transit", "engage", "seat", "release", "retreat", "home"])
@pytest.mark.parametrize("pair", [("peg", "hole"), ("gripper_L_link", "hole"), ("link6", "hole"),
                                ("gripper_R_link", "table"), ("peg", "table"), ("gripper_L_link", "peg")])
def test_contact_guard_phases(phase, pair):
    task, guard = _mock_guard(phase, pair)
    allowed = (
        pair == ("gripper_L_link", "peg")
        or (pair == ("peg", "table") and phase in guard._table_support_phases)
        or (pair == ("peg", "hole") and phase in guard._insertion_phases)
    )
    if allowed:
        guard.on_physics_step(task)
        assert guard.steps == 1
    else:
        with pytest.raises(UnStableError):
            guard.on_physics_step(task)


def test_contact_guard_speculative_pair():
    task, guard = _mock_guard("transit", ("peg", "hole"), separation=0.0004)
    guard.on_physics_step(task)
    task, guard = _mock_guard("transit", ("peg", "hole"), separation=0.0004, impulse=(0, 0, 1e-7))
    with pytest.raises(UnStableError):
        guard.on_physics_step(task)


def test_layout_spacing_full_frustum_and_urdf_reachability(task_factory):
    task = task_factory()
    robot = task.robot.left_entity
    fk = robot.create_pinocchio_model()
    index = robot.get_links().index(robot.find_link_by_name("tool_link"))
    limits = robot.get_qlimits()[:6]
    task_cfg = yaml.safe_load((ROOT / "task_config/peg_in_hole_panthera_single.yml").read_text())
    camera = task_cfg["camera"]["head_camera_pose"]
    cam = np.array(camera["position"])
    forward, left = np.array(camera["forward"]), np.array(camera["left"])
    up = np.cross(forward, left)
    cam_cfg = yaml.safe_load((ROOT / "task_config/_camera_config.yml").read_text())
    fovy = float(cam_cfg[task_cfg["camera"]["head_camera_type"]]["fovy"])
    rot_deg = float(task_cfg["domain_randomization"].get("random_head_camera_rot_deg", 0.0))
    tan_v = np.tan(np.deg2rad(fovy / 2.0 - rot_deg))
    tan_h = np.tan(np.arctan(np.tan(np.deg2rad(fovy / 2.0)) * 4 / 3) - np.deg2rad(rot_deg))
    np.random.seed(12)
    for _ in range(100):
        xy = sample_layout()
        assert np.linalg.norm(xy[0] - xy[1]) >= 0.101
        peg_r = float(np.hypot(xy[0, 0], xy[0, 1] + 0.45))
        hole_r = float(np.hypot(xy[1, 0], xy[1, 1] + 0.45))
        peg_deg = float(np.degrees(np.arctan2(xy[0, 0], xy[0, 1] + 0.45)))
        hole_deg = float(np.degrees(np.arctan2(xy[1, 0], xy[1, 1] + 0.45)))
        assert 0.220 - 1e-9 <= peg_r <= 0.320 + 1e-9
        assert 0.220 - 1e-9 <= hole_r <= 0.320 + 1e-9
        assert 15.0 - 1e-6 <= peg_deg <= 45.0 + 1e-6
        assert -15.0 - 1e-6 <= hole_deg <= 10.0 + 1e-6
        for point in xy:
            yaw = np.random.uniform(-np.pi, np.pi)
            pose = _upright_pose(point, 0.74, yaw)
            assert _tilt_deg(pose) < 1e-4
            for height in (0.080, 0.090):
                # Conservative all-yaw bounding square covers the filleted body.
                radius = np.sqrt(2)*0.0175
                corners = np.array(list(itertools.product((-radius, radius), (-radius, radius), (0, height))))
                vertices = corners + [*point, 0.74]
                relative = vertices - cam
                # Bound any camera translation with norm <= 30 mm.
                depth = relative @ forward - 0.03
                assert np.all(depth > 0.1)
                assert np.all(np.abs(relative @ left) + 0.03 < depth*tan_h)
                assert np.all(np.abs(relative @ up) + 0.03 < depth*tan_v)

            # All important insertion heights, including the peak carrying pose.
            for tip_z in (0.740, 0.771, 0.805, 0.740 + HOLE_HEIGHT + CARRY_CLEARANCE):
                # At least one of the four handle symmetries must reach with comfortable joint margin.
                valid = 0
                best_margin = 0.0
                for offset in np.arange(4)*np.pi/2:
                    jaw = [np.cos(yaw + offset), np.sin(yaw + offset), 0]
                    down = [0, 0, -1]
                    qrot = mat2quat(np.column_stack((down, jaw, np.cross(down, jaw))))
                    target = sapien.Pose([*point, tip_z + 0.060], qrot)
                    q = _cpu_ik(target)
                    if np.all(q >= limits[:, 0]) and np.all(q <= limits[:, 1]):
                        valid += 1
                        margin = float(min(np.min(q - limits[:, 0]), np.min(limits[:, 1] - q)))
                        best_margin = max(best_margin, margin)
                        fk.compute_forward_kinematics(np.r_[q, 0.0175, -0.0175])
                        actual = robot.get_root_pose() * fk.get_link_pose(index)
                        np.testing.assert_allclose(actual.p, target.p, atol=2e-6)
                        np.testing.assert_allclose(quat2mat(actual.q), quat2mat(target.q), atol=2e-6)
                        assert abs(q[4]) <= np.deg2rad(50)
                assert valid >= 1
                assert best_margin >= 0.03


def test_finger_mesh_clearance_and_handle_frames():
    urdf = ET.parse(EMBODIMENT / "panthera_6dof.urdf")
    tool = np.fromstring(urdf.find("joint[@name='tool_joint']/origin").get("xyz"), sep=" ")
    config = json.loads((ROOT / "assets/objects/peg_in_hole_peg/model_data0.json").read_text())
    for side in "LR":
        joint = urdf.find(f"joint[@name='gripper_{side}_joint']")
        offset = np.fromstring(joint.find("origin").get("xyz"), sep=" ") - tool
        vertices = trimesh.load(EMBODIMENT / f"meshes/gripper_{side}_link.STL").vertices
        extension = (vertices + offset)[:, 0].max()
        for frame in np.array(config["contact_points_pose"]):
            height = frame[1, 3]
            assert 0.050 < height < 0.090
            assert 0.030 + height - extension - HOLE_HEIGHT > 0.0045
    frames = np.array(config["contact_points_pose"])
    np.testing.assert_allclose(frames[:, 1, 3], 0.060)
    # Contact Z is always a flat-face normal in the object's X/Z plane.
    normals = frames[:, :3, 2]
    np.testing.assert_allclose(normals[:, 1], 0, atol=1e-10)
    np.testing.assert_allclose(normals @ normals.T, [[1, 0, -1, 0], [0, 1, 0, -1],
                                                 [-1, 0, 1, 0], [0, -1, 0, 1]], atol=1e-10)


def test_measured_alignment_with_slip_and_orientation_error():
    task = peg_in_hole()
    task.hole = SimpleNamespace(get_pose=lambda: sapien.Pose([0.07, -0.21, 0.74]))
    ideal = mat2quat(np.column_stack(([0, 0, -1], [1, 0, 0], [0, -1, 0])))
    wrist_q = qmult(axangle2quat([1, 0, 0], 0.005), ideal)
    wrist = np.r_[[-0.07, -0.23, 1.05], wrist_q]
    tip = np.array([-0.069, -0.232, 0.868])
    offset = quat2mat(wrist_q).T @ (tip - wrist[:3])
    targets = task._insertion_targets(wrist, tip, ideal)
    for target, dz in zip(targets, [HOLE_HEIGHT + CARRY_CLEARANCE, HOLE_HEIGHT - 0.015, 0.031]):
        predicted_tip = target[:3] + quat2mat(target[3:]) @ offset
        np.testing.assert_allclose(predicted_tip, [0.07, -0.21, 0.74 + dz])
        np.testing.assert_allclose(quat2mat(target[3:])[:, 0], [0, 0, -1], atol=1e-10)


@pytest.mark.parametrize("seed", range(6))
def test_cpu_grip_lift_two_stage_insert_and_home(task_factory, seed):
    task = task_factory(seed)
    info = task.play_once()
    assert task.check_success()
    assert info["final_xy_error_m"] < 0.001
    assert info["final_tilt_deg"] < 0.5
    assert info["final_seated_dz_m"] == pytest.approx(0.030, abs=0.0002)
    assert info["measured_carry_peak_rise_m"] >= HOLE_HEIGHT + CARRY_CLEARANCE - 0.003
    assert info["lift_tip_clearance_m"] >= CARRY_CLEARANCE - 0.003
    assert info["lift_tilt_deg"] < 2.0
    assert info["contact_steps_checked"] > 1000
    assert [p["phase"] for p in task.left_joint_path] == [
        "pre_grasp", "grasp", "lift", "transit", "engage", "seat", "retreat", "home"
    ]
    assert info["info"] == {"{A}": "the peg", "{B}": "the hole"}


def test_two_pass_serialized_replay(task_factory, tmp_path, monkeypatch):
    task = task_factory(2)
    task.save_dir = str(tmp_path)
    planned = task.play_once()
    task.save_traj_data(0)
    saved = task.load_tran_data(0)
    expected_paths = deepcopy(saved["arm_joint_path"])
    assert saved["schema_version"] == "panthera-single-v1"
    # Recreate the same scene, matching collect_data.py's setup then set_path_lst.
    for entity in list(task.scene.entities):
        task.scene.remove_entity(entity)
    replay = task_factory(2)
    replay.set_path_lst(dict(need_plan=False, **saved))
    def no_planning(*args, **kwargs):
        raise AssertionError("Rendering replay must never replan")
    replay.robot.left_plan_path = no_planning
    replay.choose_grasp_pose = no_planning
    replay.save_freq = 15
    pictures = []
    replay._take_picture = lambda: pictures.append(1)
    replay._update_render = lambda: None
    actual = replay.play_once()
    assert replay.left_cnt == len(expected_paths)
    assert replay.check_success()
    assert len(pictures) > 100
    assert actual["handle_face"] == planned["handle_face"]
    assert actual["final_seated_dz_m"] == pytest.approx(planned["final_seated_dz_m"], abs=0.0001)
    for got, expected in zip(replay.left_joint_path, expected_paths):
        assert got.keys() == expected.keys()
        for key in ("position", "velocity"):
            np.testing.assert_array_equal(got[key], expected[key])


def test_replay_rejects_missing_segment():
    task = peg_in_hole()
    task.need_plan = False
    task.left_joint_path = [{"phase": "seat"}]
    task.left_cnt = 0
    with pytest.raises(UnStableError, match="transit"):
        task._execute("transit")


def test_full_lookahead_checks_seat_before_selecting(task_factory):
    task = task_factory()
    calls = []
    def failing_seat(target, **kwargs):
        calls.append((np.array(target), kwargs))
        if abs(target[2] - (0.74 + 0.031 + 0.060 + WRIST_OFFSET)) < 0.001:
            return {"status": "Fail"}
        # Isolate sequence lookahead from IK rejection of a handle symmetry.
        # Every candidate must reach the intentionally failing sixth segment.
        return {"status": "Success", "position": np.zeros((2, 6)), "velocity": np.zeros((2, 6))}
    task.robot.left_plan_path = failing_seat
    assert task.choose_grasp_pose(task.peg, "left") == (None, None)
    assert len(calls) == 24
    for i in range(4):
        constraints = [kwargs["constraint_pose"] for _, kwargs in calls[6*i:6*i+6]]
        assert constraints == [None, task._vertical_constraint, task._vertical_constraint,
                               task._horizontal_constraint, task._vertical_constraint, task._vertical_constraint]


@pytest.fixture
def cpu_material(monkeypatch):
    # RenderMaterial construction requires Vulkan on SAPIEN 3. These tests
    # check parameters and routing while the runtime uses the real material.
    monkeypatch.setattr(sapien.render, "RenderMaterial", lambda **kw: SimpleNamespace(**kw))


def test_white_light_sampling_and_dark_material(cpu_material):
    np.random.seed(52)
    for _ in range(100):
        color = np.array(base._natural_light([1, 1, 1]))
        scale = color[1]
        assert 0.4 <= scale <= 1.15
        assert abs(color[0]/scale - 1) <= 0.06
        assert color[0] + color[2] == pytest.approx(2*scale)
        material = base._dark_table_material()
        assert 0.016 <= material.base_color[0] <= 0.038
        np.testing.assert_array_equal(material.base_color[:3], [material.base_color[0]]*3)
        assert 0.48 <= material.roughness <= 0.65
        assert material.metallic == 0


@pytest.mark.parametrize("natural,random_light,crazy", [(False, False, False), (True, False, False),
                                                        (False, True, True), (True, True, False)])
def test_natural_light_opt_in_disables_crazy(monkeypatch, natural, random_light, crazy):
    task = base.Base_Task()
    def stop(**kwargs):
        raise RuntimeError("stop before rendering")
    task.setup_scene = stop
    with pytest.raises(RuntimeError, match="stop before rendering"):
        task._init_task_env_(domain_randomization=dict(random_light=random_light, natural_light_only=natural,
                                                      crazy_random_light_rate=1))
    assert bool(task.crazy_random_light) == crazy
    assert bool(task.natural_light_only) == (natural and random_light)
    assert task.dark_table_rate == 0


def test_scene_lights_use_white_sampler(monkeypatch):
    directional, point, ambient = [], [], []
    scene = SimpleNamespace(
        set_timestep=lambda x: None, add_ground=lambda x: None,
        create_physical_material=lambda *a: None, set_ambient_light=ambient.append,
        add_directional_light=lambda direction, color, **kw: directional.append(color),
        add_point_light=lambda position, color, **kw: point.append(color),
    )
    engine = SimpleNamespace(set_renderer=lambda x: None, create_scene=lambda config: scene)
    monkeypatch.setattr(base.sapien, "Engine", lambda: engine)
    monkeypatch.setattr(base.sapien, "SapienRenderer", lambda: None)
    for name in ("set_global_config", "set_camera_shader_dir", "set_ray_tracing_samples_per_pixel",
                 "set_ray_tracing_path_depth", "set_ray_tracing_denoiser"):
        monkeypatch.setattr(sapien.render, name, lambda *a, **kw: None)
    monkeypatch.delenv("ROBOTWIN_RENDER_DEVICE", raising=False)
    task = base.Base_Task()
    task.render_freq = 0
    task.random_light = task.natural_light_only = True
    task.setup_scene(render_denoiser="none")
    assert (len(ambient), len(directional), len(point)) == (1, 1, 2)
    for color in ambient + directional + point:
        assert abs(color[0]/color[1] - 1) <= 0.06


@pytest.mark.parametrize("random_background,rate,expected", [(False, 1, False), (True, 0, False), (True, 1, True)])
def test_dark_table_opt_in(monkeypatch, cpu_material, random_background, rate, expected):
    recorded = {}
    monkeypatch.setattr(base, "create_box", lambda *a, **kw: None)
    monkeypatch.setattr(base, "create_table", lambda *a, **kw: recorded.update(kw))
    task = base.Base_Task()
    task.scene = None
    task.table_z_bias = 0
    task.random_background = random_background
    task.dark_table_rate = rate
    task.clean_background_rate = 0
    task.eval_mode = False
    task.create_table_and_wall()
    assert (recorded["tabletop_material"] is not None) == expected
    if expected:
        assert recorded["texture_id"] is None


def test_material_overrides_reach_builders(cpu_scene, cpu_material, monkeypatch):
    recorded = []
    monkeypatch.setattr(sapien.ActorBuilder, "add_visual_from_file", lambda *a, **kw: recorded.append(kw))
    a = base._dark_table_material()
    b = sapien.render.RenderMaterial(base_color=[0.8, 0.1, 0.03, 1])
    create_actor(cpu_scene, _upright_pose([0, 0], 0, 0), "peg_in_hole_peg", convex=True, visual_material=b)
    assert recorded[-1]["material"] is b
    create_actor(cpu_scene, _upright_pose([0.1, 0], 0, 0), "peg_in_hole_peg", convex=True)
    assert recorded[-1]["material"] is None
    boxes = []
    monkeypatch.setattr(sapien.ActorBuilder, "add_box_visual", lambda *a, **kw: boxes.append(kw))
    create_table(cpu_scene, sapien.Pose(), 1.2, 0.7, 0.74, texture_id="nonexistent", tabletop_material=a)
    assert boxes[0]["material"] is a
    assert all(box["material"] is not a for box in boxes[1:])


@pytest.mark.parametrize("value", [0, -0.5, 1.01, float("nan"), float("inf")])
def test_invalid_time_dilation_rejected_before_robot_load(value):
    with pytest.raises(ValueError, match="single_arm_time_dilation"):
        Robot(None, arm_mode="single", single_arm_time_dilation=value)


def test_time_dilation_forwarding(task_factory):
    task = task_factory()
    calls = []
    task.robot.left_planner.plan_path = lambda *a, **kw: calls.append(kw)
    task.robot.left_plan_path([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    assert calls[-1]["time_dilation_factor"] == 0.5


def test_configs_and_instruction_generation():
    config = yaml.safe_load((ROOT / "task_config/peg_in_hole_panthera_single.yml").read_text())
    assert config["arm_mode"] == "single"
    assert "panthera_mode" not in config
    assert config["render_denoiser"] == "none"
    assert config["domain_randomization"]["random_head_camera_rot_deg"] == 1.5
    assert config["single_arm_time_dilation"] == 0.5
    assert config["language_num"] == 6
    assert config["domain_randomization"]["natural_light_only"]
    camera = yaml.safe_load((ROOT / "task_config/_camera_config.yml").read_text())
    assert camera["D435_RGB_480p_FOV50"] == dict(fovy=50, w=640, h=480)
    assert camera["D405_480p"] == dict(fovy=58, w=640, h=480)
    assert camera["D435I_RGB_480p"] == dict(fovy=43.13, w=640, h=480)
    assert camera["D405_RGB_480p_REAL"] == dict(fovy=62.7, w=640, h=480)
    assert config["camera"]["head_camera_type"] == "D435I_RGB_480p"
    assert config["camera"]["wrist_camera_type"] == "D405_RGB_480p_REAL"
    assert yaml.safe_load((ROOT / "task_config/_eval_step_limit.yml").read_text())["peg_in_hole"] == 600
    data = json.loads((ROOT / "description/task_instruction/peg_in_hole.json").read_text())
    assert data["seen"][0] == "Pick up {A} and insert it into {B}."
    assert len(data["seen"]) == len(data["unseen"]) == 6
    generated = generate_episode_descriptions("peg_in_hole", [{"{A}": "the peg", "{B}": "the hole"}],
                                              max_descriptions=6)
    for group in ("seen", "unseen"):
        assert len(generated[0][group]) == 6
        assert len(set(generated[0][group])) == 6
        assert all("the peg" in s and "the hole" in s and "arm" not in s and "{" not in s
                   for s in generated[0][group])


def test_plan_a_camera_override_and_black_material_jitter(cpu_material, monkeypatch):
    from envs.camera.camera import Camera

    cfg = yaml.safe_load((ROOT / "task_config/peg_in_hole_panthera_single.yml").read_text())
    assert cfg["domain_randomization"]["dark_table_rate"] == 1.0
    pose = cfg["camera"]["head_camera_pose"]
    assert pose["position"] == [0.2578, 0.0519, 1.4486]
    fwd = np.array(pose["forward"], dtype=float)
    left = np.array(pose["left"], dtype=float)
    assert np.linalg.norm(fwd) == pytest.approx(1.0, abs=1e-6)
    assert np.linalg.norm(left) == pytest.approx(1.0, abs=1e-6)
    assert abs(np.dot(fwd, left)) < 1e-6
    assert np.cross(fwd, left)[2] > 0

    emb_cam = {"name": "head_camera", "position": [-0.032, -0.45, 1.35], "forward": [0.0, 0.6, -0.8], "left": [-1.0, 0.0, 0.0]}
    recorded = {}

    class DummyCam:
        def __init__(self, name):
            self.name = name
            self.entity = SimpleNamespace(set_pose=lambda p, n=name: recorded.__setitem__(n, p))

    class DummyScene:
        def add_camera(self, name, **kw):
            return DummyCam(name)

    cam_obj = Camera(
        bias=0,
        random_head_camera_dis=0,
        arm_mode="single",
        camera=dict(
            head_camera_type="D435_RGB_480p_FOV50",
            wrist_camera_type="D405_480p",
            head_camera_pose=pose,
            collect_head_camera=True,
            collect_wrist_camera=False,
        ),
        left_embodiment_config={"static_camera_list": [dict(emb_cam)]},
    )
    cam_obj.load_camera(DummyScene())
    np.testing.assert_allclose(recorded["head_camera"].p, pose["position"], atol=1e-6)
    # Ensure embodiment dict was not mutated in place
    assert cam_obj.static_camera_info_list[0]["position"] == emb_cam["position"]


def test_play_once_rejects_post_lift_tilt():
    task = peg_in_hole()
    task._physics_step_observers = []
    task.need_plan = True
    task.left_joint_path = []
    task.left_cnt = 0
    task.info = {}
    tilted_q = qmult(axangle2quat([1, 0, 0], np.deg2rad(2.5)), _upright_pose([0, 0], 0, 0).q)
    lifted = [False]

    def peg_pose():
        if not lifted[0]:
            return _upright_pose([0, 0], 0.74, 0)
        return sapien.Pose([0, 0, 0.74 + HOLE_HEIGHT + CARRY_CLEARANCE], tilted_q)

    task.peg = SimpleNamespace(get_pose=peg_pose, get_name=lambda: "peg")
    task.hole = SimpleNamespace(get_pose=lambda: sapien.Pose([0.15, 0, 0.74]), get_name=lambda: "hole")
    task.table = SimpleNamespace(get_name=lambda: "table")
    task.robot = SimpleNamespace(left_entity=SimpleNamespace(get_links=lambda: []))
    task.scene = SimpleNamespace(get_contacts=lambda: [])
    task.choose_grasp_pose = lambda *a, **kw: (
        task.info.__setitem__("handle_face", 0)
        or setattr(task, "_grasp_paths", [{"position": np.zeros((1, 6))}, {"position": np.zeros((1, 6))}, {"position": np.zeros((1, 6))}])
        or ([0]*7, [0]*7)
    )
    task.close_gripper = lambda *a, **kw: None
    task.move = lambda *a, **kw: None

    def fake_dense(action):
        if task._transfer_phase == "lift":
            lifted[0] = True

    task.take_dense_action = fake_dense
    with pytest.raises(UnStableError, match="Peg tilted during grasp/lift"):
        task.play_once()
    assert task.info["lift_tilt_deg"] == pytest.approx(2.5, abs=1e-3)
    assert task._physics_step_observers == []
    assert task._transfer_phase == "idle"


def test_peg_setup_scene_coherent_lighting_and_restore(monkeypatch):
    directional, point, ambient = [], [], []
    scene = SimpleNamespace(
        set_timestep=lambda x: None, add_ground=lambda x: None,
        create_physical_material=lambda *a: None, set_ambient_light=ambient.append,
        add_directional_light=lambda direction, color, **kw: directional.append(color),
        add_point_light=lambda position, color, **kw: point.append(color),
    )
    engine = SimpleNamespace(set_renderer=lambda x: None, create_scene=lambda config: scene)
    monkeypatch.setattr(base.sapien, "Engine", lambda: engine)
    monkeypatch.setattr(base.sapien, "SapienRenderer", lambda: None)
    for name in ("set_global_config", "set_camera_shader_dir", "set_ray_tracing_samples_per_pixel",
                 "set_ray_tracing_path_depth", "set_ray_tracing_denoiser"):
        monkeypatch.setattr(sapien.render, name, lambda *a, **kw: None)
    monkeypatch.delenv("ROBOTWIN_RENDER_DEVICE", raising=False)

    np.random.seed(7)
    task = peg_in_hole()
    task.render_freq = 0
    task.random_light = True
    task.natural_light_only = True
    task.setup_scene(render_denoiser="none")

    assert (len(ambient), len(directional), len(point)) == (1, 1, 2)
    assert task.natural_light_only is True
    assert task.random_light is True

    # All four lights must share the exact same color-temperature tint factor (R/G ratio).
    amb_rg = ambient[0][0] / ambient[0][1]
    dir_rg = directional[0][0] / directional[0][1]
    pt0_rg = point[0][0] / point[0][1]
    pt1_rg = point[1][0] / point[1][1]
    np.testing.assert_allclose([dir_rg, pt0_rg, pt1_rg], amb_rg, atol=1e-6)

    # Exposure is shared across lights with only +/-10% per-light jitter around nominal ratio (1.35/0.24).
    ratio = (directional[0][1] / 1.35) / (ambient[0][1] / 0.18)
    assert 0.90 / 1.10 - 1e-6 <= ratio <= 1.10 / 0.90 + 1e-6

    # Exception inside Base_Task.setup_scene must still restore natural_light_only and random_light.
    monkeypatch.setattr(base.Base_Task, "setup_scene", lambda self, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        task.setup_scene(render_denoiser="none")
    assert task.natural_light_only is True
    assert task.random_light is True


def test_camera_orthonormalization_vertical_fallback_and_rot_jitter():
    from envs.camera.camera import Camera

    emb_cam = {"name": "head_camera", "position": [0.0, -0.45, 1.35], "forward": [0.0, 0.6, -0.8], "left": [-1.0, 0.0, 0.0]}

    def load_with_pose(pose_override, rot_deg=0.0):
        recorded = {}

        class DummyCam:
            def __init__(self, name):
                self.name = name
                self.entity = SimpleNamespace(set_pose=lambda p, n=name: recorded.__setitem__(n, p))

        class DummyScene:
            def add_camera(self, name, **kw):
                return DummyCam(name)

        cam = Camera(
            bias=0,
            random_head_camera_dis=0,
            random_head_camera_rot_deg=rot_deg,
            arm_mode="single",
            camera=dict(
                head_camera_type="D435_RGB_480p_FOV50",
                wrist_camera_type="D405_480p",
                head_camera_pose=pose_override,
                collect_head_camera=True,
                collect_wrist_camera=False,
            ),
            left_embodiment_config={"static_camera_list": [dict(emb_cam)]},
        )
        cam.load_camera(DummyScene())
        return recorded["head_camera"]

    # Non-orthogonal left vector is Gram-Schmidt orthonormalized to a proper SO(3) matrix.
    pose = load_with_pose({"position": [0.3, -0.4, 1.32], "forward": [-1.0, 1.0, -2.0], "left": [-1.0, 0.2, -0.5]})
    R = quat2mat(pose.q)
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-6)
    assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-6)
    expected_fwd = np.array([-1.0, 1.0, -2.0]) / np.linalg.norm([-1.0, 1.0, -2.0])
    np.testing.assert_allclose(R[:, 0], expected_fwd, atol=1e-6)

    # Purely vertical forward with omitted left falls back safely to [-1, 0, 0].
    pose_vert = load_with_pose({"position": [0.0, -0.2, 1.35], "forward": [0.0, 0.0, -1.0]})
    R_vert = quat2mat(pose_vert.q)
    np.testing.assert_allclose(R_vert[:, 0], [0.0, 0.0, -1.0], atol=1e-6)
    np.testing.assert_allclose(R_vert[:, 1], [-1.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(R_vert.T @ R_vert, np.eye(3), atol=1e-6)

    # Zero forward and collinear left raise ValueError.
    with pytest.raises(ValueError, match="non-zero"):
        load_with_pose({"position": [0.0, 0.0, 1.0], "forward": [0.0, 0.0, 0.0], "left": [-1.0, 0.0, 0.0]})
    with pytest.raises(ValueError, match="collinear"):
        load_with_pose({"position": [0.0, 0.0, 1.0], "forward": [0.0, 0.0, -1.0], "left": [0.0, 0.0, 2.0]})

    # Rotation jitter produces valid SO(3) perturbations bounded by random_head_camera_rot_deg.
    nominal_pose = load_with_pose({"position": [0.3, -0.4, 1.32], "forward": [-0.45749571, 0.33549685, -0.82349228], "left": [-0.59136366, -0.806405, 0.0]}, rot_deg=0.0)
    R_nom = quat2mat(nominal_pose.q)
    np.random.seed(123)
    angles_deg = []
    for _ in range(30):
        jittered = load_with_pose({"position": [0.3, -0.4, 1.32], "forward": [-0.45749571, 0.33549685, -0.82349228], "left": [-0.59136366, -0.806405, 0.0]}, rot_deg=1.5)
        R_jit = quat2mat(jittered.q)
        np.testing.assert_allclose(R_jit.T @ R_jit, np.eye(3), atol=1e-6)
        assert np.linalg.det(R_jit) == pytest.approx(1.0, abs=1e-6)
        cos_theta = np.clip((np.trace(R_jit @ R_nom.T) - 1.0) / 2.0, -1.0, 1.0)
        angles_deg.append(float(np.degrees(np.arccos(cos_theta))))
    assert max(angles_deg) <= 1.5 + 1e-4
    assert max(angles_deg) > 0.2


def test_peg_extended_black_tabletop_and_base_plate(cpu_scene, cpu_material, monkeypatch):
    recorded = {}
    monkeypatch.setattr(base, "create_box", lambda *a, **kw: None)
    monkeypatch.setattr(base, "create_table", lambda scene, pose, **kw: recorded.update(pose=pose, **kw))
    boxes = []
    monkeypatch.setattr(sapien.ActorBuilder, "add_box_visual", lambda self, **kw: boxes.append(kw))

    task = peg_in_hole()
    task.scene = cpu_scene
    task.table_z_bias = 0.0
    task.random_background = True
    task.dark_table_rate = 1.0
    task.clean_background_rate = 1.0
    task.eval_mode = False
    task.create_table_and_wall()

    # Tabletop shifted back by -0.20 m with width=1.10 m -> covers y in [-0.75, +0.35] beneath base_link (y=-0.45).
    assert recorded["width"] == pytest.approx(1.10)
    assert recorded["pose"].p[1] == pytest.approx(-0.20)
    assert recorded["pose"].p[2] == pytest.approx(0.74)
    assert recorded["tabletop_material"] is not None
    assert task.table_xy_bias == [0, 0]

    # Visual-only 1 cm dark mounting plate sits between tabletop (0.74) and base_link (0.75) with zero collisions.
    assert task._base_plate.name == "robot_base_plate"
    np.testing.assert_allclose(task._base_plate.get_pose().p, [0.0, -0.45, 0.745], atol=1e-6)
    body = task._base_plate.find_component_by_type(sapien.physx.PhysxRigidStaticComponent)
    assert body is None or len(body.get_collision_shapes()) == 0
    assert boxes[-1]["half_size"] == [0.065, 0.065, 0.005]


def test_peg_home_atol_distinguishes_collect_and_eval_mode():
    from envs._recorded_home import RecordedHomeMixin

    task = peg_in_hole()
    task.single_arm_mode = True
    err = [0.0]
    task.robot = SimpleNamespace(
        left_homestate=[0.0] * 6,
        get_left_arm_real_jointState=lambda: [err[0], 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    )

    # Collection mode keeps strict 0.01 rad tolerance.
    task.eval_mode = False
    err[0] = 0.009
    assert task._at_home() is True
    err[0] = 0.015
    assert task._at_home() is False

    # Policy eval mode allows up to 0.08 rad (~4.6 deg), still rejecting larger offsets.
    task.eval_mode = True
    for val in (0.0167, 0.0252, 0.0523, 0.079):
        err[0] = val
        assert task._at_home() is True
    err[0] = 0.081
    assert task._at_home() is False
    # Explicit override still works in eval_mode.
    err[0] = 0.015
    assert task._at_home(atol=0.01) is False

    # Other RecordedHomeMixin subclasses retain the 0.01 rad default even in eval_mode.
    class _OtherTask(RecordedHomeMixin):
        single_arm_mode = True
        eval_mode = True
        robot = task.robot

    other = _OtherTask()
    err[0] = 0.015
    assert other._at_home() is False
