from ._base_task import Base_Task
from .utils import *
import sapien
from copy import deepcopy


def _origami_pick_pair(task):
    """Reach the necks radially, then retract while lifting both bottles."""
    left, right = ArmTag("left"), ArmTag("right")

    def grasp(bottle, arm):
        joints = task.robot.left_arm_joints if arm == "left" else task.robot.right_arm_joints
        shoulder = joints[1].global_pose.p
        height = bottle.config["extents"][1] * bottle.config["scale"][1]
        center = bottle.get_pose().p + np.array([0., 0., height - 0.022])
        delta = center - shoulder
        heading = np.arctan2(delta[1], delta[0])
        # Approach from outside the pair to keep the wrists separated at carry.
        far = delta[1] > 0.615
        if far:
            center[2] += 0.008
        sweep = 0.05 if far else 0.16
        heading += -sweep if arm == "left" else sweep
        frame = t3d.euler.euler2mat(0, 0.22, heading)
        quat = t3d.quaternions.mat2quat(frame).tolist()
        bias = task.robot.left_gripper_bias if arm == "left" else task.robot.right_gripper_bias

        def pose(distance):
            return (center - (0.12 - bias + distance) * frame[:, 0]).tolist() + quat

        return arm, [
            Action(arm, "move", target_pose=pose(0.08)),
            Action(arm, "move", target_pose=pose(0.003 if far else -0.013), constraint_pose=[1, 1, 1, 0, 0, 0]),
            Action(arm, "close", target_gripper_pos=0.40),
        ]

    if not task.move(grasp(task.bottle1, left), grasp(task.bottle2, right)):
        return

    def tighten(arm):
        # Use measured finger travel to avoid squeezing wide caps to the stop.
        entity = getattr(task.robot, f"{arm}_entity")
        joint = getattr(task.robot, f"{arm}_gripper")[0][0]
        width = entity.get_qpos()[entity.get_active_joints().index(joint)]
        opening = (width - 0.0035) / 0.05 if width > 0.021 else 0.25
        return task.close_gripper(arm, pos=opening)

    task.move(tighten(left), tighten(right))
    if not task.move(task.move_by_displacement(left, y=-0.07, z=0.085),
                     task.move_by_displacement(right, y=-0.07, z=0.085)):
        return

    def carry(bottle, arm, target):
        # Reserve room for both sets of knuckles and keep the neck grasp upright.
        sign = -1 if arm == "left" else 1
        origin = np.array(bottle.get_functional_point(0)[:3])
        wrist = task.get_arm_pose(arm)
        frame = t3d.quaternions.quat2mat(wrist[3:])
        candidates = []
        for y, z in ((0.065, -0.055), (0.078, -0.065)):
            center = np.asarray(target[:3]) + [sign * 0.065, y, z]
            for angle in (0, 0.15, 0.30, -0.15, 0.45):
                rotation = t3d.euler.euler2mat(0, 0, sign * angle)
                point = center + rotation @ (wrist[:3] - origin)
                candidates.append(point.tolist() + t3d.quaternions.mat2quat(rotation @ frame).tolist())
        if task.need_plan:
            tools = [task.robot._trans_from_gripper_to_endlink(p, arm) for p in candidates]
            feasible = getattr(task.robot, f"{arm}_planner").reachable(tools)
            for pose, valid in zip(candidates, feasible):
                if valid:
                    return task.move_to_pose(arm, pose)
        return task.move_to_pose(arm, candidates[0])

    task.move(carry(task.bottle1, left, task.left_target_pose),
              carry(task.bottle2, right, task.right_target_pose))


class pick_dual_bottles(Base_Task):

    def setup_demo(self, **kwags):
        super()._init_task_env_(**kwags)

    def load_actors(self):
        self.bottle1 = rand_create_actor(
            self,
            xlim=[-0.25, -0.05],
            ylim=[0.03, 0.23],
            modelname="001_bottle",
            rotate_rand=True,
            rotate_lim=[0, 1, 0],
            qpos=[0.66, 0.66, -0.25, -0.25],
            convex=True,
            model_id=13,
        )

        self.bottle2 = rand_create_actor(
            self,
            xlim=[0.05, 0.25],
            ylim=[0.03, 0.23],
            modelname="001_bottle",
            rotate_rand=True,
            rotate_lim=[0, 1, 0],
            qpos=[0.65, 0.65, 0.27, 0.27],
            convex=True,
            model_id=16,
        )

        render_freq = self.render_freq
        self.render_freq = 0
        for _ in range(4):
            self.together_open_gripper(save_freq=None)
        self.render_freq = render_freq

        self.add_prohibit_area(self.bottle1, padding=0.1)
        self.add_prohibit_area(self.bottle2, padding=0.1)
        target_posi = [-0.2, -0.2, 0.2, -0.02]
        self.prohibited_area.append(target_posi)
        self.left_target_pose = [-0.06, -0.105, 1, 0, 1, 0, 0]
        self.right_target_pose = [0.06, -0.105, 1, 0, 1, 0, 0]

    def play_once(self):
        if self.robot_type == "origami-v2":
            _origami_pick_pair(self)
        else:
            self._pick_pair()

        self.info["info"] = {"{A}": f"001_bottle/base13", "{B}": f"001_bottle/base16"}
        return self.info

    def _pick_pair(self):
        # Determine which arm to use for each bottle based on their x-coordinate position
        bottle1_arm_tag = ArmTag("left")
        bottle2_arm_tag = ArmTag("right")

        # Simultaneously grasp both bottles with their respective arms
        self.move(
            self.grasp_actor(self.bottle1, arm_tag=bottle1_arm_tag, pre_grasp_dis=0.08),
            self.grasp_actor(self.bottle2, arm_tag=bottle2_arm_tag, pre_grasp_dis=0.08),
        )

        # Simultaneously lift both bottles up by 0.1 meters
        self.move(
            self.move_by_displacement(arm_tag=bottle1_arm_tag, z=0.1),
            self.move_by_displacement(arm_tag=bottle2_arm_tag, z=0.1),
        )

        # Simultaneously place both bottles at their target positions
        self.move(
            self.place_actor(
                self.bottle1,
                target_pose=self.left_target_pose,
                arm_tag=bottle1_arm_tag,
                functional_point_id=0,
                pre_dis=0.0,
                dis=0.0,
                is_open=False,
            ),
            self.place_actor(
                self.bottle2,
                target_pose=self.right_target_pose,
                arm_tag=bottle2_arm_tag,
                functional_point_id=0,
                pre_dis=0.0,
                dis=0.0,
                is_open=False,
            ),
        )

    def check_success(self):
        bottle1_target = self.left_target_pose[:2]
        bottle2_target = self.right_target_pose[:2]
        eps = 0.1
        bottle1_pose = self.bottle1.get_functional_point(0)
        bottle2_pose = self.bottle2.get_functional_point(0)
        if bottle1_pose[2] < 0.78 or bottle2_pose[2] < 0.78:
            self.actor_pose = False
        return (abs(bottle1_pose[0] - bottle1_target[0]) < eps and abs(bottle1_pose[1] - bottle1_target[1]) < eps
                and bottle1_pose[2] > 0.89 and abs(bottle2_pose[0] - bottle2_target[0]) < eps
                and abs(bottle2_pose[1] - bottle2_target[1]) < eps and bottle2_pose[2] > 0.89)
