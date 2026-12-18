"""Place fruit A at a randomly chosen side of a different fruit B.

This is the four-direction companion of ``place_a2b_left`` / ``place_a2b_right``.
The placement side is sampled once per episode from the episode seed, so the
dense trajectory, the collected frames and the language instruction stay
consistent for that episode.

Side convention (world axes, matching the head-camera image):

    above  ->  +y  (away from the robot)
    below  ->  -y  (towards the robot)
    left   ->  -x  (image left)
    right  ->  +x  (image right)

Only the single-arm Panthera setup is required, but the task also runs on the
two-arm embodiment: the arm is chosen from A's x position there, exactly like
``place_a2b_left`` / ``place_a2b_right``.
"""

import numpy as np
import sapien

from fruit_catalog import sample_fruits
from ._base_task import Base_Task
from ._recorded_home import RecordedHomeMixin
from ._GLOBAL_CONFIGS import *
from .utils import *


# Unit vectors of the four placement sides in the table plane.
SIDE_VECTORS = {
    "above": (0.0, 1.0),
    "below": (0.0, -1.0),
    "left": (-1.0, 0.0),
    "right": (1.0, 0.0),
}

PLACE_OFFSET = 0.13
OBJECT_X_LIM = (-0.22, 0.22)
OBJECT_Y_LIM = (-0.2, 0.0)
MIN_PAIR_DISTANCE = 0.2


class place_a2b_quad(RecordedHomeMixin, Base_Task):

    def setup_demo(self, **kwags):
        super()._init_task_env_(**kwags)

    def _sample_side(self):
        return str(np.random.choice(list(SIDE_VECTORS)))

    def _sample_layout(self, side):
        """Sample A and B so that the placement target stays in the workspace.

        B is sampled from the part of the object region that, after applying the
        side offset, still has its target inside the region.  A is sampled from
        the full object region and kept far enough from B to avoid overlaps.
        """

        dx, dy = SIDE_VECTORS[side]

        x_min = max(OBJECT_X_LIM[0], OBJECT_X_LIM[0] - dx * PLACE_OFFSET)
        x_max = min(OBJECT_X_LIM[1], OBJECT_X_LIM[1] - dx * PLACE_OFFSET)
        y_min = max(OBJECT_Y_LIM[0], OBJECT_Y_LIM[0] - dy * PLACE_OFFSET)
        y_max = min(OBJECT_Y_LIM[1], OBJECT_Y_LIM[1] - dy * PLACE_OFFSET)

        for _ in range(200):
            object_pose = rand_pose(
                xlim=list(OBJECT_X_LIM),
                ylim=list(OBJECT_Y_LIM),
                qpos=[0.5, 0.5, 0.5, 0.5],
                rotate_rand=True,
                rotate_lim=[0, 3.14, 0],
            )
            target_pose = rand_pose(
                xlim=[x_min, x_max],
                ylim=[y_min, y_max],
                qpos=[0.5, 0.5, 0.5, 0.5],
                rotate_rand=True,
                rotate_lim=[0, 3.14, 0],
            )
            distance = np.hypot(
                object_pose.p[0] - target_pose.p[0],
                object_pose.p[1] - target_pose.p[1],
            )
            if distance >= MIN_PAIR_DISTANCE:
                return object_pose, target_pose

        raise RuntimeError(
            f"Cannot sample a valid A/B pair for side={side!r} "
            f"after 200 attempts"
        )

    def _create_object(self, pose, modelname, model_id):
        return create_actor(
            scene=self,
            pose=pose,
            modelname=modelname,
            convex=True,
            model_id=model_id,
        )

    def load_actors(self):
        self.placement_side = self._sample_side()
        object_pose, target_pose = self._sample_layout(self.placement_side)

        a, b = sample_fruits(2)
        self.name_a, self.name_b = a[0], b[0]
        self.object = self._create_object(object_pose, *a[1:])
        self.target_object = self._create_object(target_pose, *b[1:])
        self.fruit_assets = {name: f"{model}/base{idx}" for name, model, idx in (a, b)}

        self.object.set_mass(0.05)
        self.target_object.set_mass(0.05)
        self.add_prohibit_area(self.object, padding=0.05)
        self.add_prohibit_area(self.target_object, padding=0.1)

    def play_once(self):
        # A single centered arm always grasps with its only execution channel.
        # The two-arm setup keeps the original side split used by a2b.
        arm_tag = ArmTag(
            "left"
            if self.single_arm_mode
            else ("right" if self.object.get_pose().p[0] > 0 else "left")
        )

        if self.robot_type == "origami-v2":
            fruit_start = self.object.get_pose().p
            reference = self.target_object.get_pose().p
        self.move(self.grasp_actor(self.object, arm_tag=arm_tag, pre_grasp_dis=0.1))
        if self.robot_type == "origami-v2":
            self.move(self.move_by_displacement(arm_tag=arm_tag, z=0.14))
            if self.plan_success and self.object.get_pose().p[2] - fruit_start[2] < 0.10:
                raise UnStableError("Fruit slipped during lift")
        else:
            self.move(self.move_by_displacement(arm_tag=arm_tag, z=0.1, move_axis="arm"))

        dx, dy = SIDE_VECTORS[self.placement_side]
        target_pose = self.target_object.get_pose().p.tolist()
        target_pose[0] += dx * PLACE_OFFSET
        target_pose[1] += dy * PLACE_OFFSET

        if self.robot_type == "origami-v2":
            # Come down vertically to avoid sweeping the reference fruit sideways.
            target_pose[2] = fruit_start[2] + 0.015
            self.move(self._origami_upright_place(
                self.object, arm_tag, np.asarray(target_pose),
                [0., 0.35, -0.35, 0.7, -0.7, 1.05, -1.05, 1.4, -1.4, np.pi, 1.8, -1.8, 2.3, -2.3], approach=0.055,
            ))
        else:
            self.move(self.place_actor(self.object, arm_tag=arm_tag, target_pose=target_pose))

        if self.robot_type == "origami-v2" and np.linalg.norm(self.target_object.get_pose().p - reference) > 0.015:
            raise UnStableError("Reference fruit moved during transfer")

        if not self.plan_success or not self._placement_complete():
            raise UnStableError("Fruit was not placed on the requested side before homing")
        # Clear the released fruit before starting the joint-space return.
        self.move(self.move_by_displacement(arm_tag, z=0.06, move_axis="world"))
        if not self.plan_success:
            raise UnStableError("Could not retreat from placed fruit")
        self._return_home(arm_tag)
        if not self.check_success():
            raise UnStableError("Return home or final fruit placement failed")

        self.info["fruit_assets"] = self.fruit_assets
        self.info["info"] = {
            "{A}": f"the {self.name_a}",
            "{B}": f"the {self.name_b}",
            "{a}": str(arm_tag),
            "{side}": self.placement_side,
        }
        return self.info

    def check_success(self):
        return self._placement_complete() and self._at_home()

    def _placement_complete(self):
        object_pose = self.object.get_pose().p
        target_pos = self.target_object.get_pose().p
        dx, dy = SIDE_VECTORS[self.placement_side]

        delta = object_pose[:2] - target_pos[:2]
        along = delta[0] * dx + delta[1] * dy
        lateral = abs(delta[0] * (-dy) + delta[1] * dx)

        return bool(
            0.08 < along < 0.2
            and lateral < 0.05
            and self.robot.is_left_gripper_open()
            and (self.single_arm_mode or self.robot.is_right_gripper_open())
        )
