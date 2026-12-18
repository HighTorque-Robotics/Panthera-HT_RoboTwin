from ._base_task import Base_Task
from .utils import *
import sapien
import math
from ._GLOBAL_CONFIGS import *
from copy import deepcopy


class move_stapler_pad(Base_Task):

    def setup_demo(self, **kwags):
        super()._init_task_env_(**kwags)

    def load_actors(self):
        rand_pos = rand_pose(
            xlim=[-0.25, 0.25],
            ylim=[-0.2, 0.0],
            qpos=[0.5, 0.5, 0.5, 0.5],
            rotate_rand=True,
            rotate_lim=[0, 3.14, 0],
        )
        while abs(rand_pos.p[0]) < 0.05:
            rand_pos = rand_pose(
                xlim=[-0.25, 0.25],
                ylim=[-0.2, 0.0],
                qpos=[0.5, 0.5, 0.5, 0.5],
                rotate_rand=True,
                rotate_lim=[0, 3.14, 0],
            )
        self.stapler_id = np.random.choice([0, 1, 2, 3, 4, 5, 6], 1)[0]
        self.stapler = create_actor(
            scene=self,
            pose=rand_pos,
            modelname="048_stapler",
            convex=True,
            model_id=self.stapler_id,
        )

        if rand_pos.p[0] > 0:
            xlim = [0.05, 0.25]
        else:
            xlim = [-0.25, -0.05]
        target_rand_pose = rand_pose(
            xlim=xlim,
            ylim=[-0.2, 0.0],
            qpos=[1, 0, 0, 0],
            rotate_rand=False,
        )
        while (np.sqrt((target_rand_pose.p[0] - rand_pos.p[0])**2 + (target_rand_pose.p[1] - rand_pos.p[1])**2) < 0.1):
            target_rand_pose = rand_pose(
                xlim=xlim,
                ylim=[-0.2, 0.0],
                qpos=[1, 0, 0, 0],
                rotate_rand=False,
            )
        half_size = [0.055, 0.03, 0.0005]

        colors = {
            "Red": (1, 0, 0),
            "Green": (0, 1, 0),
            "Blue": (0, 0, 1),
            "Yellow": (1, 1, 0),
            "Cyan": (0, 1, 1),
            "Magenta": (1, 0, 1),
            "Black": (0, 0, 0),
            "Gray": (0.5, 0.5, 0.5),
        }

        color_items = list(colors.items())
        color_index = np.random.choice(len(color_items))
        self.color_name, self.color_value = color_items[color_index]

        self.pad = create_box(
            scene=self.scene,
            pose=target_rand_pose,
            half_size=half_size,
            color=self.color_value,
            name="box",
        )
        self.add_prohibit_area(self.stapler, padding=0.1)
        self.add_prohibit_area(self.pad, padding=0.15)

        # Create target pose by combining target position with default quaternion orientation
        self.pad_pose = self.pad.get_pose().p.tolist() + [0.707, 0, 0, 0.707]

    def _origami_place(self, arm):
        # The long axis must follow the pad. Both end-for-end orientations
        # preserve that alignment, but one can force the wrist into the torso.
        for axis in ([0, 1, 0], [0, -1, 0]):
            placement = self.place_actor(
                self.stapler, arm_tag=arm, target_pose=self.pad_pose,
                constrain="align", align_axis=axis, pre_dis_axis=[0.0, 0.0, -1.0],
                pre_dis=0.055, dis=0.004,
            )
            if not self.need_plan or not self.plan_success:
                break
            tools = [self.robot._trans_from_gripper_to_endlink(step.target_pose, arm)
                     for step in placement[1][:2]]
            if all(getattr(self.robot, f"{arm}_planner").reachable(tools)):
                break
        self.move(placement)

    def play_once(self):
        # Determine which arm to use based on stapler's position (right if on positive x, left otherwise)
        arm_tag = ArmTag("right" if self.stapler.get_pose().p[0] > 0 else "left")

        # Grasp the stapler with specified arm
        if self.robot_type == "origami-v2":
            self.move(self.grasp_actor(self.stapler, arm_tag=arm_tag, pre_grasp_dis=0.06,
                                       grasp_dis=0.005, gripper_pos=0.15))
            self.move(self.move_by_displacement(arm_tag, z=0.065))
            self._origami_place(arm_tag)
        else:
            self.move(self.grasp_actor(self.stapler, arm_tag=arm_tag, pre_grasp_dis=0.1))
            self.move(self.move_by_displacement(arm_tag, z=0.1, move_axis="arm"))
            self.move(
                self.place_actor(
                    self.stapler,
                    target_pose=self.pad_pose,
                    arm_tag=arm_tag,
                    pre_dis=0.1,
                    dis=0.0,
                    constrain="align",
                ))

        self.info["info"] = {
            "{A}": f"048_stapler/base{self.stapler_id}",
            "{B}": self.color_name,
            "{a}": str(arm_tag),
        }
        return self.info

    def check_success(self):
        stapler_pose = self.stapler.get_pose().p
        stapler_qpose = np.abs(self.stapler.get_pose().q)
        target_pos = self.pad.get_pose().p
        eps = [0.02, 0.02, 0.01]
        return (np.all(abs(stapler_pose - target_pos) < np.array(eps))
                and (stapler_qpose.max() - stapler_qpose.min()) < 0.02 and self.robot.is_left_gripper_open()
                and self.robot.is_right_gripper_open())
