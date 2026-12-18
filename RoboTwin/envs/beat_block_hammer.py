from ._base_task import Base_Task
from .utils import *
import sapien
from ._GLOBAL_CONFIGS import *


class beat_block_hammer(Base_Task):

    def setup_demo(self, **kwags):
        super()._init_task_env_(**kwags)

    def load_actors(self):
        self.hammer = create_actor(
            scene=self,
            pose=sapien.Pose([0, -0.06, 0.783], [0, 0, 0.995, 0.105]),
            modelname="020_hammer",
            convex=True,
            model_id=0,
        )
        block_pose = rand_pose(
            xlim=[-0.25, 0.25],
            ylim=[-0.05, 0.15],
            zlim=[0.76],
            qpos=[1, 0, 0, 0],
            rotate_rand=True,
            rotate_lim=[0, 0, 0.5],
        )
        while abs(block_pose.p[0]) < 0.05 or np.sum(pow(block_pose.p[:2], 2)) < 0.001:
            block_pose = rand_pose(
                xlim=[-0.25, 0.25],
                ylim=[-0.05, 0.15],
                zlim=[0.76],
                qpos=[1, 0, 0, 0],
                rotate_rand=True,
                rotate_lim=[0, 0, 0.5],
            )

        self.block = create_box(
            scene=self,
            pose=block_pose,
            half_size=(0.025, 0.025, 0.025),
            color=(1, 0, 0),
            name="box",
            is_static=True,
        )
        self.hammer.set_mass(0.001)

        self.add_prohibit_area(self.hammer, padding=0.10)
        self.prohibited_area.append([
            block_pose.p[0] - 0.05,
            block_pose.p[1] - 0.05,
            block_pose.p[0] + 0.05,
            block_pose.p[1] + 0.05,
        ])

    def play_once(self):
        # Get the position of the block's functional point
        block_pose = self.block.get_functional_point(0, "pose").p
        # Determine which arm to use based on block position (left if block is on left side, else right)
        arm_tag = ArmTag("left" if block_pose[0] < 0 else "right")

        if self.robot_type == "origami-v2":
            self._strike_from_above(arm_tag)
        else:
            # Grasp the hammer with the selected arm
            self.move(self.grasp_actor(self.hammer, arm_tag=arm_tag, pre_grasp_dis=0.12, grasp_dis=0.01))
            # Move the hammer upwards
            self.move(self.move_by_displacement(arm_tag, z=0.07, move_axis="arm"))

            # Place the hammer on the block's functional point (position 1)
            self.move(
                self.place_actor(
                    self.hammer,
                    target_pose=self.block.get_functional_point(1, "pose"),
                    arm_tag=arm_tag,
                    functional_point_id=0,
                    pre_dis=0.06,
                    dis=0,
                    is_open=False,
                ))

        self.info["info"] = {"{A}": "020_hammer/base0", "{a}": str(arm_tag)}
        return self.info

    def _strike_from_above(self, arm_tag):
        # Move down over the handle so the wrist clears the chest.
        yaw = np.pi / 2 + (0.5 if arm_tag == "right" else -0.5)
        rotation = t3d.euler.euler2mat(0, 0.6, yaw)
        quat = t3d.quaternions.mat2quat(rotation).tolist()
        grasp = self.hammer.get_contact_point(0, "pose").p - 0.12 * rotation[:, 0]
        for point in (grasp + [0, 0, 0.12], grasp):
            self.move(self.move_to_pose(arm_tag, point.tolist() + quat))
        # Leave a small gap to avoid ejecting the light hammer during closure.
        self.move(self.close_gripper(arm_tag, pos=0.18))
        self.move(self.move_by_displacement(arm_tag, z=0.065))

        # Compensate for the hammer turning slightly in the fingers during lift.
        target = self.block.get_functional_point(1, "pose").p
        for height in (0.04, 0.003):
            if not self.plan_success:
                break
            delta = target - self.hammer.get_functional_point(0, "pose").p
            self.move(self.move_by_displacement(arm_tag, x=delta[0], y=delta[1], z=delta[2] + height))

    def check_success(self):
        hammer_target_pose = self.hammer.get_functional_point(0, "pose").p
        block_pose = self.block.get_functional_point(1, "pose").p
        eps = np.array([0.02, 0.02])
        return np.all(abs(hammer_target_pose[:2] - block_pose[:2]) < eps) and self.check_actors_contact(
            self.hammer.get_name(), self.block.get_name())
