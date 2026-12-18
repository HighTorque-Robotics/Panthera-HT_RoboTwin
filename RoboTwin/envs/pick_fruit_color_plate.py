"""Pick a fruit and put it on the plate of the colour named in the instruction.

Every episode starts with one fruit of each species and three empty plates.
Their XY positions are sampled on the tabletop using the episode seed; only
one fruit/colour pair is requested per demonstration.

Run script/patch_fruit_assets.py after downloading assets to calibrate fruit sizes.

Colours are applied to the plate material at load time (the plate asset itself
is a white textured GLB), so the language colour and the rendered colour are
built from the same ``self.target_color`` value.
"""

from functools import lru_cache
from pathlib import Path

import trimesh
from transforms3d.quaternions import mat2quat
import numpy as np
import sapien
import sapien.render

from fruit_catalog import FRUIT_SPECIES, FRUIT_WIDTH_M, sample_fruits
from ._base_task import Base_Task
from ._recorded_home import RecordedHomeMixin
from ._GLOBAL_CONFIGS import *
from .utils import *


PLATE_COLORS = {
    "white": (0.92, 0.92, 0.92),
    "green": (0.05, 0.55, 0.10),
    "yellow": (0.90, 0.75, 0.05),
}

# Bounding footprint and free space between neighbouring objects, in metres.
PLATE_FOOTPRINT = 0.098
CLEARANCE = 0.025


def origami_layout(radii, clearance):
    keys = sorted(radii, key=radii.get, reverse=True)
    sizes = np.array([radii[key] for key in keys])
    gaps = sizes[:, None] + sizes + clearance + 0.001
    np.fill_diagonal(gaps, 0)
    front_plate = np.random.randint(3)
    for attempt in range(20):
        points = np.random.uniform([-0.3, -0.12], [0.3, 0.08], (64, len(keys), 2))
        for _ in range(120):
            points[:, :, 1] = np.clip(points[:, :, 1], -0.158 + sizes, 0.08)
            if attempt < 4:
                points[:, front_plate, 1] = np.minimum(points[:, front_plate, 1], -0.01)
            extent = 0.348 + 0.59 * points[:, :, 1] - 1.18 * sizes
            extent = np.minimum(extent, 0.34)
            points[:, :, 0] = np.clip(points[:, :, 0], -extent, extent)
            delta = points[:, :, None] - points[:, None, :]
            distance = np.linalg.norm(delta, axis=-1)
            overlap = np.maximum(gaps - distance, 0)
            valid = overlap.max(axis=(1, 2)) < 0.0009
            if valid.any():
                return dict(zip(keys, points[valid.argmax()]))
            points += 0.6 * (delta * (overlap / np.maximum(distance, 1e-8))[..., None]).sum(axis=2)
    raise RuntimeError('No separated fruit layout in the Origami workspace')

def sample_layout(origami=False):
    # Place larger footprints first; retry the whole layout if a late object
    # cannot fit. Keys identify objects, not slots; both axes vary every time.
    radii = {color: PLATE_FOOTPRINT for color in PLATE_COLORS}
    radii.update({name: width / 2 + 0.004 for name, width in FRUIT_WIDTH_M.items()})
    if origami:
        return origami_layout(radii, CLEARANCE)
    for _ in range(40):
        layout = {}
        for key in sorted(radii, key=radii.get, reverse=True):
            r = radii[key]
            for _ in range(150):
                xy = np.random.uniform([-0.38 + r, -0.29 + r], [0.38 - r, 0.18 - r])
                if all(np.linalg.norm(xy - pos) > r + radii[other] + CLEARANCE
                       for other, pos in layout.items()):
                    layout[key] = xy
                    break
            else:
                break
        if len(layout) == len(radii):
            return layout
    raise RuntimeError("Could not fit the three plates and seven fruits on the tabletop")

RELEASE_GAP = 0.008  # metres from the posed fruit bottom to the local plate surface
STRAWBERRY_LIFT_BUDGET = 0.07  # Wrist travel from the grasp, not absolute wrist height.
CARRY_LIFT_BUDGET = 0.12  # Demonstration quality limit relative to grasp end.

def lift_budget(name):
    return STRAWBERRY_LIFT_BUDGET if name == "strawberry" else CARRY_LIFT_BUDGET


PLATE_RADIUS = 0.075
PLATE_Z_TOL = 0.06


class _CollectionContactGuard:
    """Check every physics step of the demonstration, including the return home."""

    def __init__(self, task):
        self.plates = {plate.get_name() for plate in task.plates.values()}
        self.table = task.table.get_name()
        target = task.target_fruit.get_name()
        self.allowed_pair = {task.target_plate.get_name(), target}
        self.distractors = {fruit.get_name() for fruit in task.fruits.values()} - {target}
        self.moving_bodies = {target} | {
            link.get_name() for arm in (task.robot.left_entity, task.robot.right_entity)
            for link in arm.get_links()
        }
        self.steps = 0
        self.grasp_z = None
        self.peak_rise = 0.0

    def on_physics_step(self, task):
        self.steps += 1
        if self.grasp_z is not None and task._transfer_phase in {"lift", "transit", "lower"}:
            rise = float(task.target_fruit.get_pose().p[2]) - self.grasp_z
            self.peak_rise = max(self.peak_rise, rise)
            if self.peak_rise > lift_budget(task.target_fruit_name):
                raise UnStableError(f"Measured fruit lift exceeds budget: {self.peak_rise:.4f} m")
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
                raise UnStableError(f"Plate contact during {task._transfer_phase}: {sorted(pair)}")


def _set_actor_base_color(actor, rgb):
    """Replace a GLB's baked base-colour texture with a flat colour."""

    entity = getattr(actor, "actor", actor)
    for component in entity.get_components():
        if not isinstance(component, sapien.render.RenderBodyComponent):
            continue
        for shape in component.render_shapes:
            material = shape.material
            material.set_base_color_texture(None)
            material.set_metallic(0.0)
            material.set_roughness(0.5)
            material.set_base_color([*rgb, 1.0])


def balanced_target(episode_index):
    """Assign a target by accepted episode index, independently of scene RNG."""
    block, slot = divmod(episode_index, len(FRUIT_SPECIES) * len(PLATE_COLORS))
    rng = np.random.default_rng(block)
    fruits = rng.permutation(list(FRUIT_SPECIES))
    colors = rng.permutation(list(PLATE_COLORS))
    round_id, idx = divmod(slot, len(fruits))
    # Each seven-episode round covers every fruit. Rotate each fruit through
    # all colors, interleaving colors even in incomplete blocks.
    return str(fruits[idx]), str(colors[(idx + round_id * len(fruits)) % len(colors)])


class pick_fruit_color_plate(RecordedHomeMixin, Base_Task):

    def setup_demo(self, **kwags):
        self.balance_targets = kwags.get("balance_collection_targets", False)
        super()._init_task_env_(**kwags)

    def _create_plate(self, xy, color):
        plate = create_actor(
            self,
            pose=rand_pose(
                xlim=[xy[0]],
                ylim=[xy[1]],
                zlim=[0.74],  # Local mesh bottom is y=0; preprocess adds table_z_bias.
                qpos=[0.5, 0.5, 0.5, 0.5],  # Map mesh +Y (plate normal) to world +Z.
            ),
            modelname="003_plate",
            scale=[0.025, 0.025, 0.025],
            is_static=True,
            convex=True,
        )
        plate.set_name(f"{color}_plate")
        _set_actor_base_color(plate, PLATE_COLORS[color])
        return plate

    def _create_fruit(self, xy, modelname, model_id):
        return create_actor(
            self,
            pose=rand_pose(
                xlim=[xy[0]],
                ylim=[xy[1]],
                qpos=[0.5, 0.5, 0.5, 0.5],
            ),
            modelname=modelname,
            model_id=model_id,
            convex=True,
        )

    def load_actors(self):
        colors = list(PLATE_COLORS)
        layout = sample_layout(self.robot_type == 'origami-v2')
        self.plates = {color: self._create_plate(layout[color], color) for color in colors}
        self.fruits = {}
        self.info_assets = {}
        for name, modelname, model_id in sample_fruits(len(FRUIT_SPECIES)):
            self.fruits[name] = self._create_fruit(layout[name], modelname, model_id)
            self.fruits[name].set_name(name)
            self.info_assets[name] = f"{modelname}/base{model_id}"

        if self.balance_targets and not self.eval_mode:
            self.target_fruit_name, self.target_color = balanced_target(self.ep_num)
        else:
            self.target_fruit_name = str(np.random.choice(list(self.fruits)))
            self.target_color = str(np.random.choice(colors))
        self.target_fruit = self.fruits[self.target_fruit_name]
        self.target_plate = self.plates[self.target_color]

        for plate in self.plates.values():
            self.add_prohibit_area(plate, padding=0.1)
        for fruit in self.fruits.values():
            self.add_prohibit_area(fruit, padding=0.05)

    def check_stable(self):
        # The rounded meshes roll for a long time on spawn. Dampen only the
        # settling phase; restore each body's dynamics before the expert acts.
        bodies = [f.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
                  for f in self.fruits.values()]
        damping = [b.angular_damping for b in bodies]
        try:
            for b in bodies:
                b.angular_damping = 12.0
            stable, unstable = super().check_stable()
        finally:
            for b, original in zip(bodies, damping):
                b.angular_damping = original
        if stable:
            # Rolling during settling may invalidate a perfectly good spawn layout.
            for name, fruit in self.fruits.items():
                if not self.check_actors_contact(name, self.table.get_name()):
                    unstable.append(name)
                elif any(self.check_actors_contact(name, p.get_name()) for p in self.plates.values()):
                    unstable.append(name)
            stable = not unstable
        return stable, unstable

    def _resolve_arm(self):
        if self.single_arm_mode:
            return ArmTag("left")
        if self.robot_type == "origami-v2":
            return ArmTag("right" if self.target_fruit.get_pose().p[0] > 0 else "left")
        plate_x = self.target_plate.get_pose().p[0]
        return ArmTag("right" if plate_x > 0 else "left")

    @staticmethod
    def _approach_cost(q):
        # Radians. Prefer small wrist excursions and little backtracking;
        # also discourage long sweeps by any single joint (including J2).
        span = np.ptp(q, axis=0)
        travel = np.abs(np.diff(q, axis=0)).sum(axis=0)
        return (2 * span[4] + span[5] + 0.6 * span.max()
                + 0.3 * travel[4:].sum() + 0.1 * travel.sum())

    def _fingertip_path_filter(self, actor):
        # Settled world-space collision mesh bounds; inflate by 15 mm to cover
        # the distal 15 mm cap of each Panthera finger around its local centre.
        bounds = []
        for name, fruit in self.fruits.items():
            if fruit is not actor:
                vertices, _ = self._world_vertices(fruit, self.info_assets[name])
                bounds.append((vertices.min(axis=0) - 0.015, vertices.max(axis=0) + 0.015))
        lo, hi = np.asarray(bounds).transpose(1, 0, 2)
        arm = self.robot.left_entity
        model = arm.create_pinocchio_model()
        root = arm.get_root_pose()
        qpos = arm.get_qpos().copy()  # keep the measured opening on both fingers
        active = [j.name for j in arm.get_active_joints()]
        joints = [active.index(name) for name in self.robot.left_arm_joints_name]
        links = [link.name for link in arm.get_links()]
        tips = [(links.index(f'gripper_{side}_link'), sapien.Pose([-0.0025, y, 0]))
                for side, y in [('L', 0.004), ('R', -0.004)]]

        def path_clear(path):
            points = []
            for q in path:
                qpos[joints] = q
                model.compute_forward_kinematics(qpos)
                points.append([(root * model.get_link_pose(i) * tip).p for i, tip in tips])
            # Intersect each fingertip segment with every padded box. Parallel
            # slab axes intersect for the whole segment iff the start is inside.
            p = np.asarray(points)[:, :, None, :]
            start = p[:-1] if len(p) > 1 else p
            delta = p[1:] - start if len(p) > 1 else np.zeros_like(start)
            parallel = np.abs(delta) < 1e-9
            denom = np.where(parallel, 1., delta)
            a, b = (lo - start) / denom, (hi - start) / denom
            outside = parallel & ((start < lo) | (start > hi))
            enter = np.where(parallel, -np.inf, np.minimum(a, b)).max(axis=-1)
            leave = np.where(parallel, np.inf, np.maximum(a, b)).min(axis=-1)
            return not np.any(~outside.any(axis=-1) & (np.maximum(0, enter) <= np.minimum(1, leave)))

        return path_clear

    def choose_grasp_pose(self, actor, arm_tag, pre_dis=0.1, target_dis=0, contact_point_id=None):
        # Preserve the small strawberry's validated shallow fingertip approach.
        if not self.single_arm_mode or contact_point_id is not None:
            return super().choose_grasp_pose(actor, arm_tag, pre_dis, target_dis, contact_point_id)

        path_clear = self._fingertip_path_filter(actor)
        legacy = super().choose_grasp_pose(actor, arm_tag, pre_dis, target_dis, contact_point_id)
        if self.target_fruit_name == "strawberry" and legacy[0] is not None:
            pre_path = self.robot.left_plan_path(legacy[0])
            if pre_path['status'] == 'Success' and path_clear(pre_path['position']):
                entry = self.robot.left_plan_path(legacy[1], constraint_pose=[1,1,1,0,0,0],
                                                  last_qpos=pre_path['position'][-1])
                if entry['status'] == 'Success' and path_clear(entry['position']):
                    return legacy

        # Keep the annotated pinch centre, but explore near-side approaches
        # with different pitches and rolls (parallel jaws can swap sides).
        centre = actor.get_contact_point(0, "matrix")[:3, 3]
        wrist = np.asarray(self.get_arm_pose(arm_tag))
        dx, dy = centre[:2] - wrist[:2]
        bearing = np.arctan2(dy, dx)
        options = []
        for yaw in bearing + np.deg2rad([-45, 0, 45]):
            lateral = np.array([-np.sin(yaw), np.cos(yaw), 0.])
            for pitch in np.deg2rad([30, 50, 70, 90]):
                axis = np.array([np.cos(yaw)*np.cos(pitch), np.sin(yaw)*np.cos(pitch), -np.sin(pitch)])
                normal = np.cross(axis, lateral)
                pres, grasps = [], []
                for roll in np.arange(10) * (2*np.pi/10):
                    y = lateral*np.cos(roll) + normal*np.sin(roll)
                    quat = mat2quat(np.column_stack((axis, y, np.cross(axis, y))))
                    pres.append(np.r_[centre - (0.12 + pre_dis)*axis, quat].tolist())
                    grasps.append(np.r_[centre - (0.12 + target_dis)*axis, quat].tolist())
                batch = self.robot.left_plan_multi_path(pres)
                for j, status in enumerate(batch['status']):
                    if status == 'Success':
                        q = batch['position'][j]
                        options.append((self._approach_cost(q), pres[j], grasps[j], q))

        # Include the legacy candidate so a useful side approach is not lost.
        if legacy[0] is not None:
            path = self.robot.left_plan_path(legacy[0])
            if path['status'] == 'Success':
                q = path['position']
                options.append((self._approach_cost(q), *legacy, q))
        best, score = None, np.inf
        for lower_bound, pre, grasp, q in sorted(options, key=lambda row: row[0]):
            if lower_bound >= score:
                break
            if not path_clear(q):
                continue
            entry = self.robot.left_plan_path(grasp, constraint_pose=[1,1,1,0,0,0], last_qpos=q[-1])
            if entry['status'] != 'Success' or not path_clear(entry['position']):
                continue
            total = self._approach_cost(np.vstack((q, entry['position'])))
            if total >= score:
                continue
            lifted = np.array(grasp); lifted[2] = self._direct_transfer_height(lifted)
            if lifted[2] - grasp[2] > lift_budget(self.target_fruit_name):
                continue
            lift = self.robot.left_plan_path(lifted.tolist(), last_qpos=entry['position'][-1])
            if lift['status'] != 'Success':
                continue
            over_plate = lifted.copy()
            over_plate[:2] += self.target_plate.get_pose().p[:2] - actor.get_pose().p[:2]
            transit = self.robot.left_plan_path(over_plate.tolist(), last_qpos=lift['position'][-1])
            if transit['status'] == 'Success':
                score, best = total, (pre, grasp)
        return best if best is not None else (None, None)

    @staticmethod
    @lru_cache(maxsize=16)
    def _collision_mesh(asset, scale):
        model, variant = asset.split("/")
        mesh = trimesh.load(Path(ASSETS_PATH) / "objects" / model / "collision" / f"{variant}.glb", force="mesh")
        return np.asarray(mesh.vertices) * scale, np.asarray(mesh.faces)

    def _world_vertices(self, actor, asset):
        verts, faces = self._collision_mesh(asset, tuple(actor.config["scale"]))
        pose = actor.get_pose().to_transformation_matrix()
        return verts @ pose[:3, :3].T + pose[:3, 3], faces

    def _direct_transfer_height(self, wrist):
        fruit, _ = self._world_vertices(self.target_fruit, self.info_assets[self.target_fruit_name])
        start = self.target_fruit.get_pose().p[:2]
        end = self.target_plate.get_pose().p[:2]
        line = end - start
        radius = np.linalg.norm(fruit[:, :2] - start, axis=1).max() + 0.025
        offset = wrist[2] - fruit[:, 2].min()
        floor = offset + 0.035
        height = max(wrist[2], self.target_plate.get_pose().p[2] + floor)
        obstacles = [(f, self.info_assets[k]) for k, f in self.fruits.items() if k != self.target_fruit_name]
        obstacles.extend((plate, "003_plate/base0") for plate in self.plates.values())
        for actor, asset in obstacles:
            vertices, _ = self._world_vertices(actor, asset)
            xy = actor.get_pose().p[:2]
            closest = start + line * np.clip(np.dot(xy-start, line) / max(np.dot(line,line), 1e-12), 0, 1)
            if np.linalg.norm(xy-closest) <= radius + np.linalg.norm(vertices[:, :2]-xy, axis=1).max():
                height = max(height, wrist[2] + vertices[:, 2].max() + 0.025 - fruit[:, 2].min())
        return height

    def _release_gap(self):
        fruit, _ = self._world_vertices(self.target_fruit, self.info_assets[self.target_fruit_name])
        bottom = fruit[fruit[:, 2].argmin()]
        plate, faces = self._world_vertices(self.target_plate, "003_plate/base0")
        # Intersect the vertical line through the lowest fruit vertex with the
        # plate triangles. The uppermost intersection is the local support surface.
        a, b, c = plate[faces].transpose(1, 0, 2)
        e, f, d = b - a, c - a, bottom - a
        det = e[:, 0]*f[:, 1] - e[:, 1]*f[:, 0]
        valid = abs(det) > 1e-12
        den = np.where(valid, det, 1.)
        u = (d[:, 0]*f[:, 1] - d[:, 1]*f[:, 0]) / den
        v = (e[:, 0]*d[:, 1] - e[:, 1]*d[:, 0]) / den
        valid &= (u >= 0) & (v >= 0) & (u + v <= 1)
        if not valid.any():
            raise UnStableError("Fruit bottom is outside the target plate")
        return float(bottom[2] - (a[:, 2] + u*e[:, 2] + v*f[:, 2])[valid].max())

    def _origami_center_grasp(self, arm):
        # Near the midline, enter from the plate side so the carrying wrist
        # need not reach across the torso. Score both open fingers along entry.
        center = np.asarray(self.target_fruit.get_contact_point(0)[:3])
        others = [name for name in self.fruits if name != self.target_fruit_name]
        obstacles = np.array([self.fruits[name].get_pose().p[:2] for name in others])
        widths = np.array([FRUIT_WIDTH_M[name] for name in others])
        frames = []
        for yaw in np.deg2rad([152, 160, 168]):
            frame = t3d.euler.euler2mat(0, 0.94, yaw if arm == "right" else np.pi - yaw)
            points = [center[:2] - d * frame[:2, 0] + side * frame[:2, 1]
                      for d in (0., 0.05, 0.10) for side in (-0.05, 0.05)]
            distances = np.linalg.norm(np.array(points)[:, None] - obstacles, axis=2)
            clearance = (distances / widths).min()
            frames.append((clearance, frame))
        frame = max(frames, key=lambda option: option[0])[1]
        bias = getattr(self.robot, f"{arm}_gripper_bias")

        def pose(distance):
            wrist = center - (0.12 - bias + distance) * frame[:, 0]
            return wrist.tolist() + mat2quat(frame).tolist()

        return arm, [
            Action(arm, "move", target_pose=pose(0.10)),
            Action(arm, "move", target_pose=pose(-0.002), constraint_pose=[1, 1, 1, 0, 0, 0]),
            Action(arm, "close", target_gripper_pos=0.15),
        ]

    def play_once(self):
        arm_tag = self._resolve_arm()
        center_pick = (self.robot_type == "origami-v2" and not self.single_arm_mode
                       and abs(self.target_fruit.get_pose().p[0]) < 0.06
                       and self.target_fruit_name != "strawberry")
        if center_pick:
            arm_tag = ArmTag("right" if self.target_plate.get_pose().p[0] > 0 else "left")
        self._transfer_phase = "grasp"
        self._plate_contact_guard = _CollectionContactGuard(self)
        self.add_physics_step_observer(self._plate_contact_guard)
        try:
            # In the single-arm pear demonstration a shorter pre-grasp offset
            # reduces the detour before closing without changing the contact point.
            standoff = 0.04 if self.single_arm_mode and self.target_fruit_name == "pear" else 0.10
            # The small strawberry sits low: close 3 mm short of the annotated
            # pose rather than applying Panthera's default 20 mm insertion.
            depth = 0.003 if self.target_fruit_name == "strawberry" else 0.0
            # Keep a small commanded opening on the strawberry to limit spin
            # from squeezing the small rigid body between both fingertips.
            opening = 0.30 if self.target_fruit_name == "strawberry" else 0.0
            if center_pick:
                self.move(self._origami_center_grasp(arm_tag))
            else:
                self.move(self.grasp_actor(self.target_fruit, arm_tag=arm_tag,
                                           pre_grasp_dis=standoff, grasp_dis=depth, gripper_pos=opening))
            if not self.plan_success:
                raise UnStableError("Could not plan the target-fruit grasp")

            self._plate_contact_guard.grasp_z = float(self.target_fruit.get_pose().p[2])
            # Target the wrist height while preserving the grasp XY and orientation.
            current_ee = np.array(self.get_arm_pose(arm_tag), dtype=np.float64)
            paths = getattr(self, str(arm_tag) + '_joint_path')
            if self.need_plan:
                wrist_z, via = self._direct_transfer_height(current_ee), None
                if center_pick:
                    # Reserve tracking headroom under the measured lift budget.
                    wrist_z = min(wrist_z, current_ee[2] + lift_budget(self.target_fruit_name) - 0.016)
            else:
                # The lift segment records the planning decision. Never infer a
                # different segment count from slightly different replay poses.
                route = paths[getattr(self, str(arm_tag) + '_cnt')]['fruit_transfer']
                wrist_z, via = route['wrist_z'], route['via_xy']
            rise = float(wrist_z - current_ee[2])
            if rise > lift_budget(self.target_fruit_name):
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
                paths[-1]["fruit_transfer"] = {"wrist_z": float(wrist_z), "via_xy": self.info["transfer_via_xy"]}

            plate_pos = np.asarray(self.target_plate.get_pose().p, dtype=np.float64)
            self._transfer_phase = "transit"
            if center_pick:
                # Recenter on the measured fruit position after each short leg.
                for remaining in (4, 3, 2):
                    ee = np.asarray(self.get_arm_pose(arm_tag), dtype=np.float64)
                    ee[:2] += (plate_pos[:2] - self.target_fruit.get_pose().p[:2]) / remaining
                    self.move((arm_tag, [Action(arm_tag, "move", target_pose=ee,
                                                constraint_pose=[1, 1, 1, 0, 0, 0])]))
                    if not self.plan_success:
                        raise UnStableError("Could not plan a fruit transfer segment")
            if via is not None:  # Only legacy recordings contain an intermediate waypoint.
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

    def check_success(self):
        return self._at_home() and self._placement_complete()

    def _placement_complete(self):
        fruit_pos = self.target_fruit.get_pose().p
        plate_pos = self.target_plate.get_pose().p
        distance = np.hypot(fruit_pos[0] - plate_pos[0], fruit_pos[1] - plate_pos[1])

        for color, plate in self.plates.items():
            if color == self.target_color:
                continue
            other = plate.get_pose().p
            other_distance = np.hypot(fruit_pos[0] - other[0], fruit_pos[1] - other[1])
            if other_distance < PLATE_RADIUS:
                return False

        return bool(
            distance < PLATE_RADIUS
            and abs(fruit_pos[2] - plate_pos[2]) < PLATE_Z_TOL
            and self.check_actors_contact(self.target_fruit.get_name(), self.target_plate.get_name())
            and self.robot.is_left_gripper_open()
            and (self.single_arm_mode or self.robot.is_right_gripper_open())
        )
