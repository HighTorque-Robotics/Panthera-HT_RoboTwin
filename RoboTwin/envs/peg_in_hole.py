"""Panthera single-arm insertion of a shouldered peg into a blind bore."""

import numpy as np
import sapien
from transforms3d.quaternions import axangle2quat, mat2quat, qmult, quat2mat

from ._base_task import Base_Task
from ._recorded_home import RecordedHomeMixin
from .utils import ArmTag, UnStableError, create_actor


HOLE_HEIGHT = 0.080
# 20 mm tip clearance over the 80 mm hole (100 mm total lift) keeps J4 within the
# URDF [-1.6, +1.6] rad limit with >= 1.9 deg margin across r in [0.20, 0.35] m.
CARRY_CLEARANCE = 0.020
# RoboTwin reports the wrist 120 mm behind tool_link along tool X.
WRIST_OFFSET = 0.120


def _upright_pose(xy, z, yaw):
    q = qmult(axangle2quat([0, 0, 1], yaw), [0.5, 0.5, 0.5, 0.5])
    return sapien.Pose([*xy, z], q)


def _tilt_deg(pose):
    rotation = quat2mat(np.asarray(pose.q, dtype=np.float64))
    return float(np.degrees(np.arccos(np.clip(rotation[2, 1], -1, 1))))


def _is_physical_contact(contact):
    # PhysX reports speculative pairs separated by a positive gap with zero impulse.
    return any(p.separation <= 0 or np.any(p.impulse) for p in contact.points)


def sample_layout():
    """Sample distinct peg (right: +15..+45 deg) and hole (left: -15..+10 deg) sub-sectors, r in [22, 32] cm."""
    for _ in range(100):
        peg_r, hole_r = np.random.uniform(0.220, 0.320, 2)
        peg_ang = np.random.uniform(np.deg2rad(15.0), np.deg2rad(45.0))
        hole_ang = np.random.uniform(np.deg2rad(-15.0), np.deg2rad(10.0))
        xy = np.array([
            [peg_r * np.sin(peg_ang), peg_r * np.cos(peg_ang) - 0.45],
            [hole_r * np.sin(hole_ang), hole_r * np.cos(hole_ang) - 0.45],
        ], dtype=np.float64)
        if np.linalg.norm(xy[0] - xy[1]) >= 0.101:
            return xy
    raise UnStableError("Could not separate peg and hole in the vertical workspace")


class _PegInsertionContactGuard:
    _insertion_phases = {"engage", "seat", "release", "retreat", "home"}
    _table_support_phases = {"pre_grasp", "grasp", "lift"}
    _fingers = {"gripper_L_link", "gripper_R_link"}

    def __init__(self, task):
        self.peg = task.peg.get_name()
        self.hole = task.hole.get_name()
        self.table = task.table.get_name()
        self.links = {link.get_name() for link in task.robot.left_entity.get_links()}
        self.start_z = float(task.peg.get_pose().p[2])
        self.peak_rise = 0.0
        self.steps = 0

    def on_physics_step(self, task):
        self.steps += 1
        phase = task._transfer_phase
        if phase in {"lift", "transit", "engage", "seat"}:
            self.peak_rise = max(self.peak_rise, float(task.peg.get_pose().p[2]) - self.start_z)
        for contact in task.scene.get_contacts():
            pair = {body.entity.name for body in contact.bodies}
            forbidden = (
                (self.table in pair and pair & self._fingers)
                or (self.hole in pair and pair & self.links)
                or (self.hole in pair and self.peg in pair and phase not in self._insertion_phases)
                or (self.table in pair and self.peg in pair and phase not in self._table_support_phases)
            )
            if forbidden and _is_physical_contact(contact):
                raise UnStableError(f"Unexpected contact during {phase}: {sorted(pair)}")


class peg_in_hole(RecordedHomeMixin, Base_Task):
    # Goal-frame constraints. Tool X points down, tool Y is the jaw axis.
    _vertical_constraint = [1, 1, 1, 0, 1, 1]
    _horizontal_constraint = [1, 1, 1, 1, 0, 0]
    # Keep strict 0.01 rad settling for scripted collection; allow ~4.6 deg steady-state
    # tracking error during closed-loop policy evaluation.
    _collect_home_atol = 0.01
    _eval_home_atol = 0.08

    @property
    def home_atol(self):
        return self._eval_home_atol if getattr(self, "eval_mode", False) else self._collect_home_atol

    def setup_demo(self, **kwargs):
        if kwargs.get("arm_mode") != "single":
            raise ValueError("peg_in_hole requires arm_mode=single")
        self.active_arm_side = self.execution_arm_side = "left"
        self.color_jitter = kwargs["domain_randomization"].get("object_color_jitter", False)
        super()._init_task_env_(**kwargs)

    def setup_scene(self, **kwargs):
        # Match real studio overhead LED lighting with coherent exposure & color-temperature
        # jitter so every episode preserves bright top chamfers, dark vertical walls, and a
        # deep black bore interior rather than washed-out ambient or pitch-black frames.
        ambient = np.array([0.18, 0.18, 0.18], dtype=np.float64)
        dir_rgb = np.array([1.35, 1.35, 1.32], dtype=np.float64)
        pt0_rgb = np.array([1.20, 1.20, 1.18], dtype=np.float64)
        pt1_rgb = np.array([0.90, 0.90, 0.90], dtype=np.float64)

        coherent_natural = bool(getattr(self, "natural_light_only", False))
        if coherent_natural:
            tint = float(np.random.uniform(-0.05, 0.05))
            tint_vec = np.array([1.0 + tint, 1.0, 1.0 - tint], dtype=np.float64)
            exposure = float(np.random.uniform(0.75, 1.15))

            def _jitter(rgb):
                return (rgb * tint_vec * exposure * float(np.random.uniform(0.90, 1.10))).tolist()

            ambient = _jitter(ambient)
            dir_rgb = _jitter(dir_rgb)
            pt0_rgb = _jitter(pt0_rgb)
            pt1_rgb = _jitter(pt1_rgb)
        else:
            ambient, dir_rgb, pt0_rgb, pt1_rgb = (
                ambient.tolist(), dir_rgb.tolist(), pt0_rgb.tolist(), pt1_rgb.tolist()
            )

        kwargs.setdefault("ambient_light", ambient)
        kwargs.setdefault("direction_lights", [[[0.0, 0.25, -1.0], dir_rgb]])
        kwargs.setdefault("point_lights", [[[0.4, 0.4, 1.7], pt0_rgb], [[-0.5, 0.2, 1.7], pt1_rgb]])

        # Coherent lighting was already applied above; prevent Base_Task from applying
        # a second uncorrelated per-light [0.4, 1.15] scale.
        saved_natural = getattr(self, "natural_light_only", False)
        saved_random = getattr(self, "random_light", False)
        if coherent_natural:
            self.natural_light_only = False
            self.random_light = False
        try:
            return super().setup_scene(**kwargs)
        finally:
            self.natural_light_only = saved_natural
            self.random_light = saved_random

    def create_table_and_wall(self, table_xy_bias=[0, 0], table_height=0.74):
        # Extend the black tabletop rearward under base_link (y in [-0.75, +0.35], width=1.10 m)
        # while keeping robot_pose at [0, -0.45, 0.75] so CuRobo table collision stays clear of base_link.
        super().create_table_and_wall(
            table_xy_bias=[table_xy_bias[0], table_xy_bias[1] - 0.20],
            table_height=table_height,
            table_width=1.10,
        )
        self.table_xy_bias = list(table_xy_bias)
        # Visual-only 1 cm dark mounting plate bridging z=0.74..0.75 beneath base_link.
        if self.scene is not None:
            base_z = table_height + self.table_z_bias
            plate_builder = self.scene.create_actor_builder()
            plate_mat = sapien.render.RenderMaterial(
                base_color=[0.015, 0.015, 0.015, 1.0], roughness=0.45, metallic=0.15
            )
            plate_builder.add_box_visual(half_size=[0.065, 0.065, 0.005], material=plate_mat)
            plate_builder.set_initial_pose(sapien.Pose([0.0, -0.45, base_z + 0.005]))
            self._base_plate = plate_builder.build_static(name="robot_base_plate")

    def _in_physical_contact(self, actor_a, actor_b):
        target = {actor_a, actor_b}
        for contact in self.scene.get_contacts():
            if {body.entity.name for body in contact.bodies} == target and _is_physical_contact(contact):
                return True
        return False

    def load_actors(self):
        peg_xy, hole_xy = sample_layout()
        peg_yaw, hole_yaw = np.random.uniform(-np.pi, np.pi, 2)
        hole_material = peg_material = None
        if self.color_jitter:
            # Calibrated to real 3D-printed black PLA hole & peg under deploy manual exposure (walls ~24-38, rim ~45-70).
            h_base = float(np.random.uniform(0.008, 0.018))
            p_base = float(np.random.uniform(0.010, 0.020))
            hole_rgb = np.clip(h_base + np.random.uniform(-0.0015, 0.0015, 3), 0.006, 0.022)
            peg_rgb = np.clip(p_base + np.random.uniform(-0.0015, 0.0015, 3), 0.008, 0.024)
            hole_material = sapien.render.RenderMaterial(
                base_color=[*hole_rgb, 1.0],
                roughness=float(np.random.uniform(0.28, 0.44)),
                metallic=float(np.random.uniform(0.05, 0.10)),
            )
            peg_material = sapien.render.RenderMaterial(
                base_color=[*peg_rgb, 1.0],
                roughness=float(np.random.uniform(0.26, 0.42)),
                metallic=float(np.random.uniform(0.05, 0.10)),
            )

        # create_actor adds table_z_bias. Only the dynamic peg needs a drop gap.
        self.hole = create_actor(
            self, _upright_pose(hole_xy, 0.740, hole_yaw), "peg_in_hole_hole",
            is_static=True, convex=False, visual_material=hole_material,
        )
        self.peg = create_actor(
            self, _upright_pose(peg_xy, 0.741, peg_yaw), "peg_in_hole_peg",
            is_static=False, convex=True, visual_material=peg_material,
        )
        self.peg.set_mass(0.060)
        self._peg_body = self.peg.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        # SAPIEN default 10 mm contact margin exceeds the 1.5 mm radial bore clearance.
        bodies = [
            self._peg_body,
            self.hole.actor.find_component_by_type(sapien.physx.PhysxRigidStaticComponent),
        ]
        bodies.extend(self.robot.left_entity.get_links())
        for body in bodies:
            for shape in body.get_collision_shapes():
                shape.contact_offset = 0.0005
                shape.rest_offset = 0.0
        material = self.scene.create_physical_material(0.75, 0.50, 0.0)
        for shape in self._peg_body.get_collision_shapes():
            shape.physical_material = material
        self.add_prohibit_area(self.hole, padding=0.06)
        self.add_prohibit_area(self.peg, padding=0.06)

    def check_stable(self):
        original = self._peg_body.angular_damping
        try:
            self._peg_body.angular_damping = 12.0
            stable, unstable = super().check_stable()
        finally:
            self._peg_body.angular_damping = original
        peg = self.peg.get_name()
        table_z = float(self.hole.get_pose().p[2])
        if (
            _tilt_deg(self.peg.get_pose()) >= 2.0
            or abs(float(self.peg.get_pose().p[2]) - table_z) > 0.003
            or not self._in_physical_contact(peg, self.table.get_name())
            or self._in_physical_contact(peg, self.hole.get_name())
        ):
            return False, unstable + [peg]
        return stable, unstable

    def _insertion_targets(self, wrist, tip, orientation):
        # Transform the measured wrist-to-tip vector into the goal orientation.
        # This also accounts for rotation error at the end of the actual lift.
        offset = quat2mat(wrist[3:]).T @ (tip - wrist[:3])
        center = self.hole.get_pose().p - quat2mat(orientation) @ offset
        return [
            np.r_[center + [0, 0, dz], orientation]
            for dz in (HOLE_HEIGHT + CARRY_CLEARANCE, HOLE_HEIGHT - 0.015, 0.031)
        ]

    def _plan_sequence(self, targets):
        paths = []
        last = None
        for target, constraint in targets:
            path = self.robot.left_plan_path(target.tolist(), constraint_pose=constraint, last_qpos=last)
            if path["status"] != "Success":
                return None
            paths.append(path)
            last = path["position"][-1]
        return paths

    def _insertion_sequence(self, wrist, tip, orientation):
        pre, engage, seat = self._insertion_targets(wrist, tip, orientation)
        return [
            (pre, self._horizontal_constraint),
            (engage, self._vertical_constraint),
            (seat, self._vertical_constraint),
        ]

    def choose_grasp_pose(self, actor, arm_tag, pre_dis=0.06, target_dis=0, contact_point_id=None):
        down = np.array([0., 0., -1.])
        tip = actor.get_pose().p
        options = []
        for i, frame in actor.iter_contact_points("matrix"):
            if contact_point_id is not None and i not in np.atleast_1d(contact_point_id):
                continue
            # The four local contact Z axes are the four handle face normals.
            jaw = -frame[:3, 2].copy()
            jaw[2] = 0
            jaw_norm = np.linalg.norm(jaw)
            if jaw_norm < 1e-8:
                continue
            jaw /= jaw_norm
            quat = mat2quat(np.column_stack((down, jaw, np.cross(down, jaw))))
            # At Y=60 mm, the STL tip (5.101 mm past tool_link) clears the
            # seated shoulder by 4.899 mm while keeping the lift reachable.
            grasp = np.r_[frame[:3, 3] - down * (WRIST_OFFSET + target_dis), quat]
            pre = grasp.copy()
            pre[2] += pre_dis
            lift = grasp.copy()
            lift[2] += self.hole.get_pose().p[2] + HOLE_HEIGHT + CARRY_CLEARANCE - tip[2]
            targets = [(pre, None), (grasp, self._vertical_constraint), (lift, self._vertical_constraint)]
            paths = self._plan_sequence(targets + self._insertion_sequence(grasp, tip, quat))
            if paths is None:
                continue
            wrist = np.vstack([p["position"][:, 4:6] for p in paths])
            peaks = np.max(np.abs(wrist), axis=0) / np.deg2rad([50, 75])
            options.append(((max(peaks) > 1, max(peaks), sum(peaks)), i, pre, grasp, paths[:3]))

        if not options:
            return None, None
        _, index, pre, grasp, self._grasp_paths = min(options, key=lambda item: item[0])
        self.info["handle_face"] = index
        return pre.tolist(), grasp.tolist()

    def _execute(self, phase, path=None):
        """Record the exact accepted segment, or consume it without replanning."""
        self._transfer_phase = phase
        if self.need_plan:
            path["phase"] = phase
            self.left_joint_path.append(path)
        else:
            if self.left_cnt >= len(self.left_joint_path) or self.left_joint_path[self.left_cnt]["phase"] != phase:
                raise UnStableError(f"Missing recorded {phase} trajectory")
            path = self.left_joint_path[self.left_cnt]
            self.left_cnt += 1
        self.take_dense_action(dict(left_arm=path, left_gripper=None, right_arm=None, right_gripper=None))
        return path

    def play_once(self):
        arm = ArmTag("left")
        guard = _PegInsertionContactGuard(self)
        self._transfer_phase = "pre_grasp"
        self.add_physics_step_observer(guard)
        try:
            if self.need_plan:
                _, grasp = self.choose_grasp_pose(self.peg, arm)
                if grasp is None:
                    raise UnStableError("No feasible top-down grasp through seating")
                pre, pinch, lift = self._grasp_paths
                pre["handle_face"] = self.info["handle_face"]
            else:
                pre = pinch = lift = None

            executed_pre = self._execute("pre_grasp", pre)
            self.info["handle_face"] = executed_pre["handle_face"]
            self._execute("grasp", pinch)
            # 28 mm commanded gap gives 3.5 mm spring preload per finger.
            self.move(self.close_gripper(arm, pos=0.35))
            self._execute("lift", lift)
            peg_pose = self.peg.get_pose()
            tip = peg_pose.p
            clearance = float(tip[2] - self.hole.get_pose().p[2] - HOLE_HEIGHT)
            lift_tilt = _tilt_deg(peg_pose)
            self.info["lift_tip_clearance_m"] = clearance
            self.info["lift_tilt_deg"] = lift_tilt
            if tip[2] - guard.start_z < 0.08 or clearance < CARRY_CLEARANCE - 0.003:
                raise UnStableError(f"Insufficient measured lift, clearance {clearance:.5f} m")
            if lift_tilt >= 2.0:
                raise UnStableError(f"Peg tilted during grasp/lift: {lift_tilt:.2f} deg")

            if self.need_plan:
                wrist = np.asarray(self.get_arm_pose(arm))
                insertion = self._plan_sequence(self._insertion_sequence(wrist, tip, grasp[3:]))
                if insertion is None:
                    raise UnStableError("Cannot align and seat the measured peg")
            else:
                insertion = [None] * 3
            for phase, path in zip(("transit", "engage", "seat"), insertion):
                self._execute(phase, path)

            self._transfer_phase = "release"
            self.move(self.open_gripper(arm))
            self.delay(40)
            retreat = None
            if self.need_plan:
                target = np.asarray(self.get_arm_pose(arm))
                target[2] += 0.07
                target[3:] = grasp[3:]
                retreat = self.robot.left_plan_path(target.tolist(), constraint_pose=self._vertical_constraint)
                if retreat["status"] != "Success":
                    raise UnStableError("Vertical retreat failed")
            self._execute("retreat", retreat)
            self._transfer_phase = "home"
            self._return_home(arm)
            if not self.check_success():
                raise UnStableError("Peg not seated or arm not home")
        finally:
            self._physics_step_observers.remove(guard)
            self._transfer_phase = "idle"
            self.info["measured_carry_peak_rise_m"] = guard.peak_rise
            self.info["contact_steps_checked"] = guard.steps

        self.info["info"] = {"{A}": "the peg", "{B}": "the hole"}
        return self.info

    def check_success(self):
        pose = self.peg.get_pose()
        delta = pose.p - self.hole.get_pose().p
        xy = float(np.linalg.norm(delta[:2]))
        tilt = _tilt_deg(pose)
        dz = float(delta[2])
        if hasattr(self, "info") and isinstance(self.info, dict):
            self.info.update(final_xy_error_m=xy, final_tilt_deg=tilt, final_seated_dz_m=dz)
        return bool(
            xy < 0.003
            and tilt < 5.0
            and 0.026 <= dz <= 0.036
            and self._in_physical_contact(self.peg.get_name(), self.hole.get_name())
            and not self._in_physical_contact(self.peg.get_name(), self.table.get_name())
            and self.robot.is_left_gripper_open()
            and self._at_home()
        )
