from ._base_task import Base_Task
from ._GLOBAL_CONFIGS import ROTATE_NUM
from .utils import *
import math
import sapien


def _origami_shoe_route(self, shoe, arm, goal, target_q, lift, boxed):
    contact = shoe.get_contact_point(0, "matrix")
    aligned = contact[:3, :3] @ np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    rotation = t3d.quaternions.quat2mat(target_q) @ t3d.quaternions.quat2mat(shoe.get_pose().q).T
    yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    # Near half-turns frequently sweep the heel along the table. Screen
    # a level midpoint so the wrist can turn in two shorter movements.
    split = not boxed and abs(yaw) > 2.1
    count = 6 if split else 5
    if not self.need_plan:
        return [self.get_arm_pose(arm)] * count

    # Only the box accepts both toe directions.
    turns = sorted((yaw, yaw - np.copysign(np.pi, yaw)), key=abs)
    if not boxed:
        turns = [yaw, yaw - 0.07, yaw + 0.07]
    drop = 0.041 if boxed else lift - 0.012
    routes = []
    if self.robot_type == "origami-v2":
        # Use the full finger pad on the shoe waist. Keep a little extra
        # clearance at entry, before the fingers descend past the collar.
        depth = 0.002 if boxed else 0.004
        pre_height = 0.095 if boxed else 0.092
        if split:
            # Stay on the carrying arm's side of the pad during a long turn.
            goal = goal + [-0.026 if arm == "left" else 0.026, 0, 0]
    for pitch in (0, 0.15, -0.15, 0.3, -0.3, 0.45, -0.45, 0.6, -0.6, 0.75, -0.75):
        for flip in (1, -1):
            frame = aligned @ t3d.euler.euler2mat(0, pitch, 0) @ np.diag([1, flip, flip])
            wrist = contact[:3, 3] - 0.128 * frame[:, 0]
            if self.robot_type == "origami-v2":
                wrist += depth * frame[:, 0]
            q = t3d.quaternions.mat2quat(frame)
            for angle in turns:
                turn = t3d.euler.euler2mat(0, 0, angle)
                dest = goal + turn @ (wrist - shoe.get_pose().p)
                out_q = t3d.quaternions.mat2quat(turn @ frame)
                route = [np.r_[wrist + [0, 0, 0.082], q], np.r_[wrist, q],
                         np.r_[wrist + [0, 0, lift], q]]
                if self.robot_type == "origami-v2":
                    route[0][2] = wrist[2] + pre_height
                if split:
                    half = t3d.euler.euler2mat(0, 0, angle / 2)
                    center = (goal + shoe.get_pose().p + [0, 0, lift]) / 2
                    mid = center + half @ (wrist - shoe.get_pose().p)
                    route.append(np.r_[mid, t3d.quaternions.mat2quat(half @ frame)])
                route.extend([np.r_[dest, out_q], np.r_[dest - [0, 0, drop], out_q]])
                routes.append(route)

    if self.robot_type == "origami-v2":
        if split:
            # Reverse the finger orientation for a half-turn to keep the last
            # wrist joint away from its stop at the end of the transfer.
            routes.sort(key=lambda route: t3d.quaternions.quat2mat(route[1][3:])[:, 1] @ aligned[:, 1])

    # A reachable grasp alone can strand the wrist at the rim of the box.
    planner = getattr(self.robot, f"{arm}_planner")
    tools = [self.robot._trans_from_gripper_to_endlink(p, arm) for route in routes for p in route]
    feasible = [ok for i in range(0, len(tools), ROTATE_NUM)
                for ok in planner.reachable(tools[i:i + ROTATE_NUM])]
    for route, valid in zip(routes, np.reshape(feasible, (-1, count))):
        if all(valid):
            return route
    raise UnStableError(f"No reachable shoe transfer for {arm}")


def transfer_origami_shoe(self, shoe, arm, target, target_q, boxed=False):
    # Move each shoe independently so one wrist never waits under load
    # while the other shoe is placed and the other arm returns home.
    lift = 0.132 if boxed else 0.062
    route = _origami_shoe_route(self, shoe, arm, target + [0, 0, lift], target_q, lift, boxed)
    start = shoe.get_pose().p.copy()
    # Reduce preload on the long transfers to avoid squeezing the
    # tapered sides out of the grasp as the wrist turns.
    opening = 0.57 if boxed or len(route) == 6 else 0.48
    if self.robot_type == "origami-v2":
        # Avoid excessive squeeze at the narrow waist of a tapered shoe.
        opening = max(opening, 0.54)
        if boxed:
            # Descend in two strokes so that the jaws frame the collar
            # before making the final short approach to the waist.
            self.move(self.move_to_pose(arm, route[0]))
            if not self.plan_success:
                return
            route[0] = route[1].copy()
            route[0][2] += 0.031
    self.move((arm, [Action(arm, "move", target_pose=route[0]),
                     Action(arm, "move", target_pose=route[1],
                            constraint_pose=None if boxed else [1, 1, 1, 0, 0, 0]),
                     Action(arm, "close", target_gripper_pos=opening)]))
    if not self.plan_success:
        return
    if np.linalg.norm(shoe.get_pose().p[:2] - start[:2]) > 0.018:
        raise UnStableError("Shoe displaced during approach")
    self.move(self.move_by_displacement(arm, z=lift))
    if not self.plan_success:
        return
    if shoe.get_pose().p[2] < start[2] + lift - 0.024:
        raise UnStableError("Shoe slipped during lift")
    for waypoint in route[3:-1]:
        self.move(self.move_to_pose(arm, waypoint))
        if not self.plan_success:
            return
    if np.linalg.norm(shoe.get_pose().p[:2] - target[:2]) > 0.055:
        raise UnStableError("Shoe slipped during transfer")
    self.move(self.move_to_pose(arm, route[-1]))
    self.move(self.open_gripper(arm))
    if boxed:
        self.move(self.move_by_displacement(arm, z=0.075))
    else:
        # Stay clear of the shoe during release. Free retreats can rotate
        # the wrist into the heel at the edge of its orientation workspace.
        self.delay(1)


class place_shoe(Base_Task):

    def setup_demo(self, is_test=False, **kwags):
        super()._init_task_env_(**kwags)

    def load_actors(self):
        self.target_block = create_box(
            scene=self,
            pose=sapien.Pose([0, -0.08, 0.74], [1, 0, 0, 0]),
            half_size=(0.13, 0.05, 0.0005),
            color=(0, 0, 1),
            is_static=True,
            name="box",
        )
        self.target_block.config["functional_matrix"] = [[
            [0.0, -1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0],
            [0.0, 0.0, 0.0, 1.0],
        ], [
            [0.0, -1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0],
            [0.0, 0.0, 0.0, 1.0],
        ]]

        shoes_pose = rand_pose(
            xlim=[-0.25, 0.25],
            ylim=[-0.1, 0.05],
            ylim_prop=True,
            rotate_rand=True,
            rotate_lim=[0, 3.14, 0],
            qpos=[0.707, 0.707, 0, 0],
        )
        while np.sum(pow(shoes_pose.get_p()[:2] - np.zeros(2), 2)) < 0.0225:
            shoes_pose = rand_pose(
                xlim=[-0.25, 0.25],
                ylim=[-0.1, 0.05],
                ylim_prop=True,
                rotate_rand=True,
                rotate_lim=[0, 3.14, 0],
                qpos=[0.707, 0.707, 0, 0],
            )
        self.shoe_id = np.random.choice([i for i in range(10)])
        self.shoe = create_actor(
            scene=self,
            pose=shoes_pose,
            modelname="041_shoe",
            convex=True,
            model_id=self.shoe_id,
        )

        self.prohibited_area.append([-0.2, -0.15, 0.2, -0.01])
        self.add_prohibit_area(self.shoe, padding=0.1)

    def play_once(self):
        shoe_pose = self.shoe.get_pose().p
        arm_tag = ArmTag("left" if shoe_pose[0] < 0 else "right")

        if self.robot_type == "origami-v2":
            transfer_origami_shoe(self, self.shoe, arm_tag, self.target_block.get_pose().p,
                                  [0.5, 0.5, -0.5, -0.5])
            self.info["info"] = {"{A}": f"041_shoe/base{self.shoe_id}", "{a}": str(arm_tag)}
            return self.info

        # Grasp the shoe with specified pre-grasp distance and gripper position
        self.move(self.grasp_actor(self.shoe, arm_tag=arm_tag, pre_grasp_dis=0.1, gripper_pos=0))

        # Lift the shoe up by 0.07 meters in z-direction
        self.move(self.move_by_displacement(arm_tag=arm_tag, z=0.07))

        # Get target's functional point as target pose
        target_pose = self.target_block.get_functional_point(0)
        # Place the shoe on the target with alignment constraint and specified pre-placement distance
        self.move(
            self.place_actor(
                self.shoe,
                arm_tag=arm_tag,
                target_pose=target_pose,
                functional_point_id=0,
                pre_dis=0.12,
                constrain="align",
            ))
        # Open the gripper to release the shoe
        self.move(self.open_gripper(arm_tag=arm_tag))

        self.info["info"] = {"{A}": f"041_shoe/base{self.shoe_id}", "{a}": str(arm_tag)}
        return self.info

    def check_success(self):
        shoe_pose_p = np.array(self.shoe.get_pose().p)
        shoe_pose_q = np.array(self.shoe.get_pose().q)
        if shoe_pose_q[0] < 0:
            shoe_pose_q *= -1
        target_pose_p = np.array([0, -0.08])
        target_pose_q = np.array([0.5, 0.5, -0.5, -0.5])
        eps = np.array([0.05, 0.02, 0.07, 0.07, 0.07, 0.07])
        return (np.all(abs(shoe_pose_p[:2] - target_pose_p) < eps[:2])
                and np.all(abs(shoe_pose_q - target_pose_q) < eps[-4:]) and self.is_left_gripper_open()
                and self.is_right_gripper_open())
