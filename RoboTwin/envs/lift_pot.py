from ._base_task import Base_Task
from .utils import *
import sapien
import math


class lift_pot(Base_Task):

    def setup_demo(self, is_test=False, **kwags):
        self.panthera_mode = bool(kwags.get("panthera_mode", False))
        super()._init_task_env_(**kwags)

    def load_actors(self):
        self.model_name = "060_kitchenpot"
        self.model_id = 0 if self.panthera_mode else np.random.randint(0, 2)
        self.pot = rand_create_sapien_urdf_obj(
            scene=self,
            modelname=self.model_name,
            modelid=self.model_id,
            xlim=[-0.05, 0.05],
            ylim=[-0.05, 0.05],
            rotate_rand=True,
            rotate_lim=[0, 0, np.pi / 8],
            qpos=[0.704141, 0, 0, 0.71006],
        )
        x, y = self.pot.get_pose().p[0], self.pot.get_pose().p[1]
        self.prohibited_area.append([x - 0.3, y - 0.1, x + 0.3, y + 0.1])

    def _origami_low_handles(self, left, right):
        # The flat handles sit below the lip. Pinch them from above and below
        # with the wrists outside the pan, instead of descending into the rim.
        points = [np.asarray(self.pot.get_contact_point(i)[:3]) for i in range(2)]
        span = points[1] - points[0]
        heading = np.arctan2(span[1], span[0]) + np.pi / 2

        def grasp(arm, center, side):
            frame = t3d.euler.euler2mat(-side * np.pi / 2, 0.46, heading + side * 0.70)
            tool = 0.12 - getattr(self.robot, f"{arm}_gripper_bias")
            q = t3d.quaternions.mat2quat(frame)
            pre = center - (tool + 0.042) * frame[:, 0] + [0, 0, 0.020]
            wrist = center - (tool - 0.016) * frame[:, 0]
            return arm, [Action(arm, "move", target_pose=np.r_[pre, q]),
                         Action(arm, "move", target_pose=np.r_[wrist, q], constraint_pose=[1, 1, 1, 0, 0, 0]),
                         Action(arm, "close")]

        self.move(self.close_gripper(left, pos=0.28), self.close_gripper(right, pos=0.28))
        self.move(grasp(left, points[0], -1), grasp(right, points[1], 1))
        if not self.plan_success:
            return
        # Do not lift a tilted or one-sided grip.
        for i, arm in enumerate((left, right)):
            tcp = np.asarray(getattr(self.robot, f"get_{arm}_tcp_pose")()[:3])
            if np.linalg.norm(tcp - self.pot.get_contact_point(i)[:3]) > 0.024:
                raise UnStableError("Pot handle shifted before lift")
        self.move(self.move_by_displacement(left, z=0.065), self.move_by_displacement(right, z=0.065))

    def play_once(self):
        left_arm_tag = ArmTag("left")
        right_arm_tag = ArmTag("right")
        if self.robot_type == "origami-v2" and self.model_id == 1:
            self._origami_low_handles(left_arm_tag, right_arm_tag)
            self.info["info"] = {"{A}": f"{self.model_name}/base{self.model_id}"}
            return self.info
        # Close both left and right grippers to half position
        self.move(
            self.close_gripper(left_arm_tag, pos=0.5),
            self.close_gripper(right_arm_tag, pos=0.5),
        )
        # Grasp the pot with both arms at specified contact points
        self.move(
            self.grasp_actor(
                self.pot,
                left_arm_tag,
                pre_grasp_dis=0.035,
                contact_point_id=0,
            ),
            self.grasp_actor(
                self.pot,
                right_arm_tag,
                pre_grasp_dis=0.035,
                contact_point_id=1,
            ),
        )
        # Lift the pot by moving both arms upward to target height (0.88)
        self.move(
            self.move_by_displacement(left_arm_tag, z=0.88 - self.pot.get_pose().p[2]),
            self.move_by_displacement(right_arm_tag, z=0.88 - self.pot.get_pose().p[2]),
        )

        self.info["info"] = {"{A}": f"{self.model_name}/base{self.model_id}"}
        return self.info

    def check_success(self):
        pot_pose = self.pot.get_pose()
        left_end = np.array(self.robot.get_left_tcp_pose()[:3])
        right_end = np.array(self.robot.get_right_tcp_pose()[:3])
        left_grasp = np.array(self.pot.get_contact_point(0)[:3])
        right_grasp = np.array(self.pot.get_contact_point(1)[:3])
        pot_dir = get_face_prod(pot_pose.q, [0, 0, 1], [0, 0, 1])
        return (pot_pose.p[2] > 0.82 and np.sqrt(np.sum((left_end - left_grasp)**2)) < 0.03
                and np.sqrt(np.sum((right_end - right_grasp)**2)) < 0.03 and pot_dir > 0.8)
