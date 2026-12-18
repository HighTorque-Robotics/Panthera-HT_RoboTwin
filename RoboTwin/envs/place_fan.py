from ._base_task import Base_Task
from .utils import *
import sapien
import math
from copy import deepcopy
import numpy as np


class place_fan(Base_Task):

    def setup_demo(self, is_test=False, **kwargs):
        super()._init_task_env_(**kwargs)

    def load_actors(self):
        rand_pos = rand_pose(
            xlim=[-0.1, 0.1],
            ylim=[-0.15, -0.05],
            qpos=[0.0, 0.0, 0.707, 0.707],
            rotate_rand=True,
            rotate_lim=[0, 2 * np.pi, 0],
        )
        id_list = [4, 5]
        self.fan_id = np.random.choice(id_list)
        self.fan = create_actor(
            scene=self,
            pose=rand_pos,
            modelname="099_fan",
            convex=True,
            model_id=self.fan_id,
        )
        self.fan.set_mass(0.01)

        xlim = [0.15, 0.25] if self.fan.get_pose().p[0] > 0 else [-0.25, -0.15]
        rand_pos = rand_pose(
            xlim=xlim,
            ylim=[-0.15, -0.05],
        )

        colors = {
            "Red": (1, 0, 0),
            "Green": (0, 1, 0),
            "Blue": (0, 0, 1),
            "Yellow": (1, 1, 0),
            "Cyan": (0, 1, 1),
            "Magenta": (1, 0, 1),
            "Black": (0, 0, 0),
            "Gray": (0.5, 0.5, 0.5),
            "Orange": (1, 0.5, 0),
            "Purple": (0.5, 0, 0.5),
            "Brown": (0.65, 0.4, 0.16),
            "Pink": (1, 0.75, 0.8),
            "Lime": (0.5, 1, 0),
            "Olive": (0.5, 0.5, 0),
            "Teal": (0, 0.5, 0.5),
            "Maroon": (0.5, 0, 0),
            "Navy": (0, 0, 0.5),
            "Coral": (1, 0.5, 0.31),
            "Turquoise": (0.25, 0.88, 0.82),
            "Indigo": (0.29, 0, 0.51),
            "Beige": (0.96, 0.91, 0.81),
            "Tan": (0.82, 0.71, 0.55),
            "Silver": (0.75, 0.75, 0.75),
        }

        color_items = list(colors.items())
        idx = np.random.choice(len(color_items))
        self.color_name, self.color_value = color_items[idx]

        self.pad = create_box(
            scene=self.scene,
            pose=rand_pos,
            half_size=(0.05, 0.05, 0.001),
            color=self.color_value,
            name="box",
        )

        self.pad.set_mass(1)
        self.add_prohibit_area(self.fan, padding=0.07)
        self.prohibited_area.append([
            rand_pos.p[0] - 0.15,
            rand_pos.p[1] - 0.15,
            rand_pos.p[0] + 0.15,
            rand_pos.p[1] + 0.15,
        ])
        # Get the target pose for placing the fan from the pad's current pose
        target_pose = self.pad.get_pose().p
        self.target_pose = target_pose.tolist() + [1, 0, 0, 0]

    def _origami_rim_grasp(self, arm, landing):
        # A rim grasp leaves very little room for wrist rotation. Check the
        # arc to the pad with both finger orientations before committing.
        opening = 0.245 if self.fan_id == 4 else 0.27
        if not self.need_plan:
            return self.grasp_actor(self.fan, arm, pre_grasp_dis=0.05, gripper_pos=opening)
        fan = self.fan.get_pose()
        contact = self.fan.get_contact_point(0, "matrix")
        aligned = contact[:3, :3] @ np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
        rotation = t3d.quaternions.quat2mat(fan.q)
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
        if abs(yaw) < 0.75:
            # For a small correction, keep the natural front approach. A
            # strongly tilted replacement can drag the base through the pad.
            return self.grasp_actor(self.fan, arm, pre_grasp_dis=0.05, gripper_pos=opening)
        planner = getattr(self.robot, f"{arm}_planner")
        for pitch in (0., 0.15, -0.15, 0.3, -0.3, 0.45, -0.45, 0.6, -0.6, 0.75, -0.75):
            for flip in (1, -1):
                frame = aligned @ t3d.euler.euler2mat(0, pitch, 0) @ np.diag([1, flip, flip])
                wrist = contact[:3, 3] - 0.124 * frame[:, 0]
                if self.robot_type == "origami-v2":
                    wrist += 0.001 * frame[:, 0]
                q = t3d.quaternions.mat2quat(frame)
                poses = [np.r_[wrist + [0, 0, 0.05], q], np.r_[wrist, q], np.r_[wrist + [0, 0, 0.035], q]]
                for t in (0.2, 0.4, 0.6, 0.8, 1.):
                    turn = t3d.euler.euler2mat(0, 0, -yaw * t)
                    center = fan.p + t * (landing - fan.p) + [0, 0, 0.011 if t == 1 else 0.035]
                    poses.append(np.r_[center + turn @ (wrist - fan.p), t3d.quaternions.mat2quat(turn @ frame)])
                if all(planner.reachable([self.robot._trans_from_gripper_to_endlink(p, arm) for p in poses])):
                    return arm, [Action(arm, "move", target_pose=poses[0]),
                                 Action(arm, "move", target_pose=poses[1]),
                                 Action(arm, "close", target_gripper_pos=opening)]
        if self.robot_type == "origami-v2":
            # Slide along the rim when its centre is out of reach. Keep
            # both fingers at the same height throughout the pinch.
            for offset in (-0.014, 0.014):
                edge = contact[:3, 3] + offset * contact[:3, 0]
                for pitch in (0., -0.3, 0.3, -0.6, 0.6):
                    for flip in (1, -1):
                        frame = aligned @ t3d.euler.euler2mat(0, pitch, 0) @ np.diag([1, flip, flip])
                        wrist = edge - 0.124 * frame[:, 0]
                        q = t3d.quaternions.mat2quat(frame)
                        entry = [np.r_[wrist + [0, 0, h], q] for h in (0.038, 0., 0.035)]
                        if all(planner.reachable([self.robot._trans_from_gripper_to_endlink(p, arm) for p in entry])):
                            return arm, [Action(arm, "move", target_pose=entry[0]),
                                         Action(arm, "move", target_pose=entry[1]),
                                         Action(arm, "close", target_gripper_pos=opening)]
        return self.grasp_actor(self.fan, arm, pre_grasp_dis=0.05, grasp_dis=0.004, gripper_pos=opening)

    def _origami_transfer(self, arm):
        rotation = t3d.quaternions.quat2mat(self.fan.get_pose().q)
        small_turn = abs(np.arctan2(rotation[1, 0], rotation[0, 0])) < 0.75
        inset = (0.025 if small_turn else 0.018) * (1 if arm == "left" else -1)
        landing = self.pad.get_pose().p + [inset, 0, 0]
        if self.robot_type == "origami-v2":
            # Retain room for the elbow while turning near the pad edge.
            landing[1] = min(landing[1], -0.082)
        self.move(self._origami_rim_grasp(arm, landing))
        self.move(self.move_by_displacement(arm, z=0.035))
        # Turn about the actual fan centre in short steps, preserving pitch and roll.
        for remaining in range(5, 0, -1):
            if not self.plan_success:
                return
            fan = self.fan.get_pose()
            rotation = t3d.quaternions.quat2mat(fan.q)
            yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
            ee = np.asarray(self.get_arm_pose(arm))
            if np.linalg.norm(ee[:3] - fan.p) > 0.33:
                raise UnStableError("Fan slipped out of the rim grasp")
            if self.robot_type == "origami-v2":
                if fan.p[2] < self.pad.get_pose().p[2] + 0.014:
                    raise UnStableError("Fan slipped before reaching the pad")
            turn = t3d.euler.euler2mat(0, 0, -yaw / (remaining + (0.8 if small_turn else 0.18)))
            # Land on the inboard part of the pad. Descending on the final
            # leg avoids an elbow configuration change while carrying the fan.
            height = 0.011 if remaining == 1 else 0.035
            step = (landing + [0, 0, height] - fan.p) / remaining
            wrist = fan.p + turn @ (ee[:3] - fan.p) + step
            q = t3d.quaternions.mat2quat(turn @ t3d.quaternions.quat2mat(ee[3:]))
            self.move(self.move_to_pose(arm, np.r_[wrist, q]))
        self.move(self.open_gripper(arm))
        self.delay(2)

    def play_once(self):
        # Determine which arm is closer to the object based on x-coordinate of the fan's position
        arm_tag = ArmTag("right" if self.fan.get_pose().p[0] > 0 else "left")

        if self.robot_type == "origami-v2":
            self._origami_transfer(arm_tag)
        else:
            # Grasp the fan with the selected arm
            self.move(self.grasp_actor(self.fan, arm_tag=arm_tag, pre_grasp_dis=0.05))
            # Lift the fan slightly after grasping
            self.move(self.move_by_displacement(arm_tag=arm_tag, z=0.05))

            # Place the fan onto the pad with alignment constraint along specified axes
            self.move(
                self.place_actor(
                    self.fan,
                    arm_tag=arm_tag,
                    target_pose=self.target_pose,
                    constrain="align",
                    pre_dis=0.04,
                    dis=0.005,
                ))

        self.info["info"] = {
            "{A}": f"099_fan/base{self.fan_id}",
            "{B}": self.color_name,
            "{a}": str(arm_tag),
        }
        return self.info

    def check_success(self):
        fan_qpose = self.fan.get_pose().q
        fan_pose = self.fan.get_pose().p

        target_pose = self.target_pose[:3]
        target_qpose = np.array([0.707, 0.707, 0.0, 0.0])

        if fan_qpose[0] < 0:
            fan_qpose *= -1

        eps = np.array([0.05, 0.05, 0.05, 0.05])

        return (np.all(abs(fan_qpose - target_qpose) < eps[-4:]) and self.robot.is_left_gripper_open()
                and self.robot.is_right_gripper_open()) and (np.all(abs(fan_pose - target_pose) < np.array([0.04, 0.04, 0.04])))
