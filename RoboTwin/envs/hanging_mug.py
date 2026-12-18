from ._base_task import Base_Task
from .utils import *
import numpy as np
from ._GLOBAL_CONFIGS import *


class hanging_mug(Base_Task):

    def setup_demo(self, is_test=False, **kwags):
        super()._init_task_env_(**kwags)

    def load_actors(self):
        self.mug_id = np.random.choice([i for i in range(10)])
        self.mug = rand_create_actor(
            self,
            xlim=[-0.25, -0.1],
            ylim=[-0.05, 0.05],
            ylim_prop=True,
            modelname="039_mug",
            rotate_rand=True,
            rotate_lim=[0, 1.57, 0],
            qpos=[0.707, 0.707, 0, 0],
            convex=True,
            model_id=self.mug_id,
        )

        rack_pose = rand_pose(
            xlim=[0.1, 0.3],
            ylim=[0.13, 0.17],
            rotate_rand=True,
            rotate_lim=[0, 0.2, 0],
            qpos=[-0.22, -0.22, 0.67, 0.67],
        )

        self.rack = create_actor(self, pose=rack_pose, modelname="040_rack", is_static=True, convex=True)

        self.add_prohibit_area(self.mug, padding=0.1)
        self.add_prohibit_area(self.rack, padding=0.1)
        self.middle_pos = [0.0, -0.15, 0.75, 1, 0, 0, 0]

    def _origami_hook_poses(self, actions, target):
        # Roll about the hook axis. The handle centre and insertion axis stay
        # fixed, while the gripper gains room to avoid the wrist limits.
        axis = t3d.quaternions.quat2mat(target[3:])[:, 2]
        center = np.asarray(target[:3])
        variants = []
        # The hook can pass through the handle from either side. Rotate the
        # mug about the handle itself, preserving both insertion positions.
        across = t3d.quaternions.quat2mat(target[3:])[:, 0]
        for flip in (np.eye(3), t3d.axangles.axangle2mat(across, np.pi)):
            for angle in (0., 0.25, -0.25, 0.5, -0.5, 0.75, -0.75, 1., -1.,
                          1.25, -1.25, 1.5, -1.5, 1.8, -1.8, 2.1, -2.1, 2.4, -2.4, np.pi):
                turn = t3d.axangles.axangle2mat(axis, angle) @ flip
                pair = []
                for action, distance in zip(actions[:2], (-0.025, 0.013)):
                    pose = action.target_pose
                    handle = center + distance * axis
                    position = handle + turn @ (pose[:3] - handle)
                    rotation = turn @ t3d.quaternions.quat2mat(pose[3:])
                    pair.append(position.tolist() + t3d.quaternions.mat2quat(rotation).tolist())
                variants.append(pair)
        for start in range(0, len(variants), ROTATE_NUM // 2):
            batch = variants[start:start + ROTATE_NUM // 2]
            tools = [self.robot._trans_from_gripper_to_endlink(p, "right") for pair in batch for p in pair]
            valid = np.reshape(self.robot.right_planner.reachable(tools), (-1, 2)).all(axis=1)
            if valid.any():
                actions[0].target_pose, actions[1].target_pose = batch[np.argmax(valid)]
                return

    def play_once(self):
        # Initialize arm tags for grasping and hanging
        grasp_arm_tag = ArmTag("left")
        hang_arm_tag = ArmTag("right")

        # Move the grasping arm to the mug's position and grasp it
        if self.robot_type == "origami-v2":
            # A rim is only a few millimetres thick. Start with a smaller
            # aperture to avoid striking the far rim with the inside finger.
            self.move(self.close_gripper(grasp_arm_tag, pos=0.60))
        self.move(self.grasp_actor(self.mug, arm_tag=grasp_arm_tag, pre_grasp_dis=0.05))
        self.move(self.move_by_displacement(arm_tag=grasp_arm_tag, z=0.08))

        # Stage the mug farther into the right wrist's workspace before regrasping.
        middle = self.middle_pos
        if self.robot_type == "origami-v2":
            if not self.plan_success:
                return self.info
            if self.mug.get_pose().p[2] < 0.78:
                raise UnStableError("Mug slipped during the first lift")
            middle = [0.035, -0.055, *middle[2:]]
        self.move(
            self.place_actor(self.mug,
                             arm_tag=grasp_arm_tag,
                             target_pose=middle,
                             pre_dis=0.05,
                             dis=0.0,
                             constrain="free"))
        self.move(self.move_by_displacement(arm_tag=grasp_arm_tag, z=0.1))

        if self.robot_type == "origami-v2":
            # Let the mug settle before computing contact points for the other hand.
            self.delay(30)

        # Grasp the mug with the hanging arm, and move the grasping arm back to its origin
        home = self.back_to_origin(grasp_arm_tag)
        if self.robot_type == "origami-v2":
            self.move(home)
            self.move(self.close_gripper(hang_arm_tag, pos=0.48))
        regrasp = self.grasp_actor(self.mug, arm_tag=hang_arm_tag, pre_grasp_dis=0.05,
                                   grasp_dis=0.001 if self.robot_type == "origami-v2" else 0.0)
        if self.robot_type == "origami-v2":
            # A small wrist rotation is needed when changing approach direction.
            for action in regrasp[1]:
                action.args.pop("constraint_pose", None)
            self.move(regrasp)
        else:
            self.move(home, regrasp)
        lift_quat = None if self.robot_type == "origami-v2" else GRASP_DIRECTION_DIC["front"]
        self.move(self.move_by_displacement(arm_tag=hang_arm_tag, z=0.1, quat=lift_quat))

        if self.robot_type == "origami-v2":
            if not self.plan_success:
                return self.info
            if np.linalg.norm(self.mug.get_pose().p - self.robot.get_right_tcp_pose()[:3]) > 0.20:
                raise UnStableError("Mug slipped during regrasp")

        # Target pose for hanging the mug is the functional point of the rack
        target_pose = self.rack.get_functional_point(0)
        origami = self.robot_type == "origami-v2"
        hang = self.place_actor(self.mug,
                                arm_tag=hang_arm_tag,
                                target_pose=target_pose,
                                functional_point_id=0,
                                constrain="align",
                                pre_dis=0.025 if origami else 0.05,
                                dis=-0.013 if origami else -0.05,
                                pre_dis_axis='fp')
        if origami and self.need_plan and self.plan_success:
            self._origami_hook_poses(hang[1], target_pose)
        if self.robot_type == "origami-v2":
            # Measure the handle again after the long wrist rotation. A thin
            # rim can pivot in the fingers on the way to the hook.
            self.move((hang_arm_tag, [hang[1].pop(0)]))
            if not self.plan_success:
                return self.info
            axis = t3d.quaternions.quat2mat(target_pose[3:])[:, 2]
            handle = np.asarray(self.mug.get_functional_point(0)[:3])
            error = np.asarray(target_pose[:3]) - 0.025 * axis - handle
            if np.linalg.norm(error) > 0.065:
                raise UnStableError("Mug slipped on approach to hook")
            if self.need_plan:
                goal = np.asarray(hang[1][0].target_pose)
                candidates = [np.r_[goal[:3] + scale * error + depth * axis, goal[3:]]
                              for scale, depth in ((1., 0.009), (1., 0.), (0.5, 0.), (0., 0.))]
                tools = [self.robot._trans_from_gripper_to_endlink(p, "right") for p in candidates]
                valid = self.robot.right_planner.reachable(tools)
                if np.any(valid):
                    hang[1][0].target_pose = candidates[np.argmax(valid)].tolist()
        self.move(hang)
        self.move(self.move_by_displacement(arm_tag=hang_arm_tag, z=0.1, move_axis='arm'))
        self.info["info"] = {"{A}": f"039_mug/base{self.mug_id}", "{B}": "040_rack/base0"}
        return self.info

    def check_success(self):
        mug_function_pose = self.mug.get_functional_point(0)[:3]
        rack_pose = self.rack.get_pose().p
        rack_function_pose = self.rack.get_functional_point(0)[:3]
        rack_middle_pose = (rack_pose + rack_function_pose) / 2
        eps = 0.02
        return (np.all(abs((mug_function_pose - rack_middle_pose)[:2]) < eps) and self.is_right_gripper_open()
                and mug_function_pose[2] > 0.86)
