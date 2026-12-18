"""V2 of pick_fruit_color_plate (6 fruits, no pineapple) with improved poses & clearances."""

import numpy as np
from transforms3d.quaternions import mat2quat

from fruit_catalog import FRUIT_SPECIES, FRUIT_WIDTH_M
from .pick_fruit_color_plate import (
    PLATE_COLORS,
    PLATE_FOOTPRINT,
    RELEASE_GAP,
    _CollectionContactGuard,
    origami_layout,
    pick_fruit_color_plate,
)
from .utils import UnStableError


FRUIT_NAMES_V2 = [name for name in FRUIT_SPECIES if name != "pineapple"]
CLEARANCE_V2 = 0.028
STRAWBERRY_LIFT_BUDGET_V2 = 0.16
CARRY_LIFT_BUDGET_V2 = 0.22
TABLE_X_LIM_V2 = (-0.36, 0.36)
TABLE_Y_LIM_V2 = (-0.24, 0.19)
MAX_ABS_J5_RAD_V2 = np.deg2rad(50.0)
MAX_ABS_J6_RAD_V2 = np.deg2rad(75.0)


def lift_budget_v2(name):
    return STRAWBERRY_LIFT_BUDGET_V2 if name == "strawberry" else CARRY_LIFT_BUDGET_V2


def balanced_target_v2(ep_num):
    colors = list(PLATE_COLORS)
    idx = int(ep_num) % (len(FRUIT_NAMES_V2) * len(colors))
    return FRUIT_NAMES_V2[idx // len(colors)], colors[idx % len(colors)]


def sample_fruits_v2():
    out = []
    for name in FRUIT_NAMES_V2:
        variants = FRUIT_SPECIES[name]
        modelname, model_id = variants[int(np.random.randint(len(variants)))]
        out.append((name, modelname, model_id))
    return out


def _wrist_within_limits_v2(q_traj):
    q = np.asarray(q_traj, dtype=np.float64)
    if q.ndim == 1:
        q = q[None, :]
    if q.shape[1] < 6:
        return True
    return bool(
        np.max(np.abs(q[:, 4])) <= MAX_ABS_J5_RAD_V2
        and np.max(np.abs(q[:, 5])) <= MAX_ABS_J6_RAD_V2
    )


def sample_layout_v2(origami=False):
    radii = {color: PLATE_FOOTPRINT for color in PLATE_COLORS}
    radii.update({name: FRUIT_WIDTH_M[name] / 2 + 0.004 for name in FRUIT_NAMES_V2})
    if origami:
        return origami_layout(radii, CLEARANCE_V2)
    for _ in range(80):
        layout = {}
        for key in sorted(radii, key=radii.get, reverse=True):
            r = radii[key]
            lo = [TABLE_X_LIM_V2[0] + r, TABLE_Y_LIM_V2[0] + r]
            hi = [TABLE_X_LIM_V2[1] - r, TABLE_Y_LIM_V2[1] - r]
            for _ in range(200):
                xy = np.random.uniform(lo, hi)
                if all(
                    np.linalg.norm(xy - pos) > r + radii[other] + CLEARANCE_V2
                    for other, pos in layout.items()
                ):
                    layout[key] = xy
                    break
            else:
                break
        if len(layout) == len(radii):
            return layout
    raise RuntimeError("Could not fit the three plates and six fruits on the v2 tabletop")


class _CollectionContactGuardV2(_CollectionContactGuard):
    def on_physics_step(self, task):
        self.steps += 1
        q_arm = np.asarray(task.robot.get_left_arm_jointState()[:6], dtype=np.float64)
        if abs(q_arm[4]) > MAX_ABS_J5_RAD_V2:
            raise UnStableError(
                f"|J5| exceeds 50 deg limit during {task._transfer_phase}: {np.rad2deg(q_arm[4]):.1f} deg"
            )
        if abs(q_arm[5]) > MAX_ABS_J6_RAD_V2:
            raise UnStableError(
                f"|J6| exceeds 75 deg limit during {task._transfer_phase}: {np.rad2deg(q_arm[5]):.1f} deg"
            )
        if self.grasp_z is not None and task._transfer_phase in {"lift", "transit", "lower"}:
            rise = float(task.target_fruit.get_pose().p[2]) - self.grasp_z
            self.peak_rise = max(self.peak_rise, rise)
            if self.peak_rise > lift_budget_v2(task.target_fruit_name):
                raise UnStableError(f"Measured fruit lift exceeds v2 budget: {self.peak_rise:.4f} m")
        for contact in task.scene.get_contacts():
            pair = {body.entity.name for body in contact.bodies}
            if pair & self.distractors and pair & self.moving_bodies:
                if any(np.linalg.norm(point.impulse) > 1e-6 for point in contact.points):
                    raise UnStableError(f"Distractor fruit contact during {task._transfer_phase}: {sorted(pair)}")
            if self.table in pair and pair.intersection({"gripper_L_link", "gripper_R_link"}):
                if any(np.linalg.norm(point.impulse) > 1e-6 for point in contact.points):
                    raise UnStableError(f"Finger/table contact during {task._transfer_phase}: {sorted(pair)}")
            if self.table in pair or not self.plates.intersection(pair):
                continue
            if task._transfer_phase in {"lower", "release", "retreat", "home"} and pair == self.allowed_pair:
                continue
            if any(np.linalg.norm(point.impulse) > 1e-6 for point in contact.points):
                raise UnStableError(f"Unexpected plate contact during {task._transfer_phase}: {sorted(pair)}")


class pick_fruit_color_plate_v2(pick_fruit_color_plate):
    @staticmethod
    def _approach_cost(q):
        q = np.asarray(q, dtype=np.float64)
        base = pick_fruit_color_plate._approach_cost(q)
        return float(base + 1.5 * np.max(np.abs(q[:, 4])) + 0.8 * np.max(np.abs(q[:, 5])))

    def load_actors(self):
        colors = list(PLATE_COLORS)
        layout = sample_layout_v2(self.robot_type == 'origami-v2')
        self.plates = {color: self._create_plate(layout[color], color) for color in colors}
        self.fruits = {}
        self.info_assets = {}
        for name, modelname, model_id in sample_fruits_v2():
            self.fruits[name] = self._create_fruit(layout[name], modelname, model_id)
            self.fruits[name].set_name(name)
            self.info_assets[name] = f"{modelname}/base{model_id}"

        if self.balance_targets and not self.eval_mode:
            self.target_fruit_name, self.target_color = balanced_target_v2(self.ep_num)
        else:
            self.target_fruit_name = str(np.random.choice(list(self.fruits)))
            self.target_color = str(np.random.choice(colors))
        self.target_fruit = self.fruits[self.target_fruit_name]
        self.target_plate = self.plates[self.target_color]

        for plate in self.plates.values():
            self.add_prohibit_area(plate, padding=0.1)
        for fruit in self.fruits.values():
            self.add_prohibit_area(fruit, padding=0.05)

    def choose_grasp_pose(self, actor, arm_tag, pre_dis=0.1, target_dis=0, contact_point_id=None):
        if not self.single_arm_mode or contact_point_id is not None:
            return super(pick_fruit_color_plate, self).choose_grasp_pose(
                actor, arm_tag, pre_dis, target_dis, contact_point_id
            )

        path_clear = self._fingertip_path_filter(actor)
        legacy = super(pick_fruit_color_plate, self).choose_grasp_pose(
            actor, arm_tag, pre_dis, target_dis, contact_point_id
        )
        if self.target_fruit_name == "strawberry" and legacy[0] is not None:
            pre_path = self.robot.left_plan_path(legacy[0])
            if (
                pre_path["status"] == "Success"
                and path_clear(pre_path["position"])
                and _wrist_within_limits_v2(pre_path["position"])
            ):
                entry = self.robot.left_plan_path(
                    legacy[1], constraint_pose=[1, 1, 1, 0, 0, 0], last_qpos=pre_path["position"][-1]
                )
                if (
                    entry["status"] == "Success"
                    and path_clear(entry["position"])
                    and _wrist_within_limits_v2(entry["position"])
                ):
                    return legacy

        centre = actor.get_contact_point(0, "matrix")[:3, 3]
        wrist = np.asarray(self.get_arm_pose(arm_tag))
        dx, dy = centre[:2] - wrist[:2]
        bearing = np.arctan2(dy, dx)

        def _search(pitch_degs, yaw_offsets_deg):
            options = []
            for yaw in bearing + np.deg2rad(yaw_offsets_deg):
                lateral = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
                for pitch_deg in pitch_degs:
                    pitch = np.deg2rad(pitch_deg)
                    pitch_penalty = 0.015 * max(0.0, 75.0 - pitch_deg)
                    axis = np.array([
                        np.cos(yaw) * np.cos(pitch),
                        np.sin(yaw) * np.cos(pitch),
                        -np.sin(pitch),
                    ])
                    normal = np.cross(axis, lateral)
                    pres, grasps = [], []
                    for roll in np.arange(10) * (2 * np.pi / 10):
                        y = lateral * np.cos(roll) + normal * np.sin(roll)
                        quat = mat2quat(np.column_stack((axis, y, np.cross(axis, y))))
                        pres.append(np.r_[centre - (0.12 + pre_dis) * axis, quat].tolist())
                        grasps.append(np.r_[centre - (0.12 + target_dis) * axis, quat].tolist())
                    batch = self.robot.left_plan_multi_path(pres)
                    for j, status in enumerate(batch["status"]):
                        if status == "Success":
                            q = batch["position"][j]
                            options.append(
                                (self._approach_cost(q) + pitch_penalty, pitch_penalty, pres[j], grasps[j], q)
                            )

            best, score = None, np.inf
            for lower_bound, pitch_penalty, pre, grasp, q in sorted(options, key=lambda row: row[0]):
                if lower_bound >= score:
                    break
                if not path_clear(q) or not _wrist_within_limits_v2(q):
                    continue
                entry = self.robot.left_plan_path(
                    grasp, constraint_pose=[1, 1, 1, 0, 0, 0], last_qpos=q[-1]
                )
                if (
                    entry["status"] != "Success"
                    or not path_clear(entry["position"])
                    or not _wrist_within_limits_v2(entry["position"])
                ):
                    continue
                total = self._approach_cost(np.vstack((q, entry["position"]))) + pitch_penalty
                if total >= score:
                    continue
                lifted = np.array(grasp)
                lifted[2] = self._direct_transfer_height(lifted)
                if lifted[2] - grasp[2] > lift_budget_v2(self.target_fruit_name):
                    continue
                lift = self.robot.left_plan_path(lifted.tolist(), last_qpos=entry["position"][-1])
                if lift["status"] != "Success" or not _wrist_within_limits_v2(lift["position"]):
                    continue
                over_plate = lifted.copy()
                over_plate[:2] += self.target_plate.get_pose().p[:2] - actor.get_pose().p[:2]
                transit = self.robot.left_plan_path(over_plate.tolist(), last_qpos=lift["position"][-1])
                if transit["status"] == "Success" and _wrist_within_limits_v2(transit["position"]):
                    score, best = total, (pre, grasp)
            return best

        best = _search(pitch_degs=[80, 70, 60], yaw_offsets_deg=[-25, 0, 25])
        if best is not None:
            return best
        best = _search(pitch_degs=[50, 45], yaw_offsets_deg=[-40, 0, 40])
        if best is not None:
            return best
        return (None, None)

    def _direct_transfer_height(self, wrist):
        fruit, _ = self._world_vertices(self.target_fruit, self.info_assets[self.target_fruit_name])
        start = self.target_fruit.get_pose().p[:2]
        end = self.target_plate.get_pose().p[:2]
        line = end - start
        radius = np.linalg.norm(fruit[:, :2] - start, axis=1).max() + 0.030
        offset = wrist[2] - fruit[:, 2].min()
        floor = offset + 0.080
        height = max(wrist[2], self.target_plate.get_pose().p[2] + floor)
        obstacles = [(f, self.info_assets[k]) for k, f in self.fruits.items() if k != self.target_fruit_name]
        obstacles.extend((plate, "003_plate/base0") for plate in self.plates.values())
        for actor, asset in obstacles:
            vertices, _ = self._world_vertices(actor, asset)
            xy = actor.get_pose().p[:2]
            closest = start + line * np.clip(
                np.dot(xy - start, line) / max(np.dot(line, line), 1e-12), 0, 1
            )
            if np.linalg.norm(xy - closest) <= radius + np.linalg.norm(vertices[:, :2] - xy, axis=1).max():
                height = max(height, wrist[2] + vertices[:, 2].max() + 0.040 - fruit[:, 2].min())
        return height

    def play_once(self):
        arm_tag = self._resolve_arm()
        self._transfer_phase = "grasp"
        self._plate_contact_guard = _CollectionContactGuardV2(self)
        self.add_physics_step_observer(self._plate_contact_guard)
        try:
            standoff = 0.04 if self.single_arm_mode and self.target_fruit_name == "pear" else 0.10
            depth = 0.003 if self.target_fruit_name == "strawberry" else 0.0
            opening = 0.24 if self.target_fruit_name == "strawberry" else 0.0
            self.move(
                self.grasp_actor(
                    self.target_fruit,
                    arm_tag=arm_tag,
                    pre_grasp_dis=standoff,
                    grasp_dis=depth,
                    gripper_pos=opening,
                )
            )
            if not self.plan_success:
                raise UnStableError("Could not plan the target-fruit grasp")

            self._plate_contact_guard.grasp_z = float(self.target_fruit.get_pose().p[2])
            current_ee = np.array(self.get_arm_pose(arm_tag), dtype=np.float64)
            paths = getattr(self, str(arm_tag) + "_joint_path")
            if self.need_plan:
                wrist_z, via = self._direct_transfer_height(current_ee), None
            else:
                route = paths[getattr(self, str(arm_tag) + "_cnt")]["fruit_transfer"]
                wrist_z, via = route["wrist_z"], route["via_xy"]
            rise = float(wrist_z - current_ee[2])
            if rise > lift_budget_v2(self.target_fruit_name):
                raise UnStableError(f"Direct fruit transfer requires {rise:.3f} m lift; resample layout")
            self.info["commanded_wrist_rise_m"] = rise
            current_ee[2] = wrist_z
            self.info["transfer_wrist_above_plate_m"] = float(wrist_z - self.target_plate.get_pose().p[2])
            self.info["transfer_via_xy"] = None if via is None else np.asarray(via).tolist()
            self._transfer_phase = "lift"
            self.move(self.move_to_pose(arm_tag, current_ee))
            if not self.plan_success:
                raise UnStableError("Could not plan vertical high clearance lift")

            if self.need_plan:
                paths[-1]["fruit_transfer"] = {
                    "wrist_z": float(wrist_z),
                    "via_xy": self.info["transfer_via_xy"],
                }

            plate_pos = np.asarray(self.target_plate.get_pose().p, dtype=np.float64)
            self._transfer_phase = "transit"
            if via is not None:
                detour = np.array(self.get_arm_pose(arm_tag), dtype=np.float64)
                detour[:2] += np.asarray(via) - self.target_fruit.get_pose().p[:2]
                self.move(self.move_to_pose(arm_tag, detour))
                if not self.plan_success:
                    raise UnStableError("Could not plan low detour around fruit")
            current_ee = np.asarray(self.get_arm_pose(arm_tag), dtype=np.float64)
            current_ee[:2] += plate_pos[:2] - np.asarray(self.target_fruit.get_pose().p[:2])
            self.move(self.move_to_pose(arm_tag, current_ee))
            if not self.plan_success:
                raise UnStableError("Could not plan high transfer above target plate")

            self._transfer_phase = "lower"
            current_ee = np.asarray(self.get_arm_pose(arm_tag), dtype=np.float64)
            current_ee[2] += RELEASE_GAP - self._release_gap()
            self.move(self.move_to_pose(arm_tag, current_ee))
            if not self.plan_success:
                raise UnStableError("Could not plan descent to target plate")
            gap = self._release_gap()
            if not 0 <= gap <= 0.010:
                raise UnStableError(f"Unsafe pre-release fruit clearance: {gap:.4f} m")
            self.info["release_gap_m"] = gap

            self._transfer_phase = "release"
            self.move(self.open_gripper(arm_tag=arm_tag))
            self.delay(60)
            self._transfer_phase = "retreat"
            self.move(self.move_by_displacement(arm_tag=arm_tag, z=0.10, move_axis="arm"))

            if not self.plan_success or not self._placement_complete():
                raise UnStableError("Fruit was not placed before returning home")
            self._transfer_phase = "home"
            self._return_home(arm_tag)
            if not self.check_success():
                raise UnStableError("Return home did not finish with fruit on the plate")

        finally:
            self._transfer_phase = "idle"
            self._physics_step_observers.remove(self._plate_contact_guard)

        self.info["measured_carry_peak_rise_m"] = self._plate_contact_guard.peak_rise
        self.info["plate_contact_steps_checked"] = self._plate_contact_guard.steps
        self.info["fruit_assets"] = self.info_assets
        self.info["info"] = {
            "{A}": f"the {self.target_fruit_name}",
            "{color}": self.target_color,
            "{a}": str(arm_tag),
        }
        return self.info
