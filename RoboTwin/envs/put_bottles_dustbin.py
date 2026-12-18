from ._base_task import Base_Task
from .utils import *
import sapien
from copy import deepcopy


class put_bottles_dustbin(Base_Task):

    def setup_demo(self, **kwags):
        super()._init_task_env_(table_xy_bias=[0.3, 0], **kwags)

    def load_actors(self):
        pose_lst = []
        if self.robot_type == 'origami-v2':
            for _ in range(500):
                positions = np.random.uniform([-0.19, -0.105], [0.19, -0.015], (3, 2))
                distances = np.linalg.norm(positions - np.roll(positions, 1, axis=0), axis=1)
                if np.min(distances) >= 0.13 and np.min(np.abs(positions[:, 0])) >= 0.025:
                    break
            else:
                raise UnStableError('Unable to separate bottles in the workspace')

        def create_bottle(model_id):
            bottle_pose = rand_pose(
                xlim=[-0.25, 0.3],
                ylim=[0.03, 0.23],
                rotate_rand=False,
                rotate_lim=[0, 1, 0],
                qpos=[0.707, 0.707, 0, 0],
            )
            tag = True
            gen_lim = 100
            if self.robot_type == 'origami-v2':
                bottle_pose.p = [*positions[len(pose_lst)], bottle_pose.p[2]]
                tag = False
            i = 1
            while tag and i < gen_lim:
                tag = False
                if np.abs(bottle_pose.p[0]) < 0.05:
                    tag = True
                for pose in pose_lst:
                    if (np.sum(np.power(np.array(pose[:2]) - np.array(bottle_pose.p[:2]), 2)) < 0.0169):
                        tag = True
                        break
                if tag:
                    i += 1
                    bottle_pose = rand_pose(
                        xlim=[-0.25, 0.3],
                        ylim=[0.03, 0.23],
                        rotate_rand=False,
                        rotate_lim=[0, 1, 0],
                        qpos=[0.707, 0.707, 0, 0],
                    )
            pose_lst.append(bottle_pose.p[:2])
            bottle = create_actor(
                self,
                bottle_pose,
                modelname="114_bottle",
                convex=True,
                model_id=model_id,
            )

            return bottle

        self.bottles = []
        self.bottles_data = []
        self.bottle_id = [1, 2, 3]
        self.bottle_num = 3
        for i in range(self.bottle_num):
            bottle = create_bottle(self.bottle_id[i])
            self.bottles.append(bottle)
            self.add_prohibit_area(bottle, padding=0.1)

        self.dustbin = create_actor(
            self.scene,
            pose=sapien.Pose([-0.45, -0.055 if self.robot_type == 'origami-v2' else 0, 0], [0.5, 0.5, 0.5, 0.5]),
            modelname="011_dustbin",
            convex=True,
            is_static=True,
        )
        self.delay(2)
        self.right_middle_pose = [0, 0.0, 0.88, 0, 1, 0, 0]

    def _origami_discard(self, bottle, arm):
        left, right = ArmTag("left"), ArmTag("right")

        def pinch(side, center, pitch, yaw, insertion):
            frame = t3d.euler.euler2mat(0, pitch, yaw)
            bias = getattr(self.robot, f"{side}_gripper_bias")

            def pose(distance):
                wrist = center - (0.12 - bias + distance) * frame[:, 0]
                return wrist.tolist() + t3d.quaternions.mat2quat(frame).tolist()

            if self.robot_type == "origami-v2":
                # A steep pickup on the near side leaves room to descend
                # past the rim. Far bottles still require a shallow reach.
                planner = getattr(self.robot, f"{side}_planner")
                for tilt in ((0.38, 0.51, pitch, 0.62) if not far else (pitch, 0.28, 0.08)):
                    for delta in (0., 0.18, -0.18):
                        frame = t3d.euler.euler2mat(0, tilt, yaw + delta)
                        route = [pose(0.055), pose(-insertion)]
                        if self.need_plan and not all(planner.reachable([
                                self.robot._trans_from_gripper_to_endlink(p, side) for p in route])):
                            continue
                        self.move((side, [
                            Action(side, "move", target_pose=route[0]),
                            Action(side, "move", target_pose=route[1], constraint_pose=[1, 1, 1, 0, 0, 0]),
                            Action(side, "close", target_gripper_pos=0.04 if far else 0.12),
                        ]))
                        return
                raise UnStableError("No reachable bottle grasp")
            self.move((side, [
                Action(side, "move", target_pose=pose(0.05)),
                Action(side, "move", target_pose=pose(-insertion),
                       constraint_pose=[1, 1, 1, 0, 0, 0]),
                Action(side, "close"),
            ]))

        # Aim at the neck. The top is much closer to shoulder height than the body.
        height = bottle.config["extents"][1] * bottle.config["scale"][1]
        center = bottle.get_pose().p + [0., 0., height - 0.025]
        shoulder = getattr(self.robot, f"{arm}_arm_joints")[1].global_pose.p
        radial = center - shoulder
        far = radial[1] > 0.53
        if not far:
            center[2] -= 0.03
        if self.robot_type == "origami-v2":
            if not far:
                center[2] = bottle.get_pose().p[2] + min(0.164, height - 0.066)
        pinch(arm, center, 0.18 if far else 0.27, np.arctan2(radial[1], radial[0]), 0.009)
        self.move(self.move_by_displacement(arm, y=-0.12 if far else -0.015, z=0.07 if far else 0.06))
        if not self.plan_success:
            return
        if bottle.get_pose().p[2] < 0.77:
            raise UnStableError("Bottle slipped during the first lift")
        if arm == right:
            if self.robot_type == "origami-v2":
                # Transfer via a standing bottle, so the left arm can take
                # the upper body without trapping the opposite gripper.
                stage = np.array([-0.015, -0.075, 0.744 + self.table_z_bias])
                self.move(self._origami_upright_place(
                    bottle, right, stage, (0.55, 0.35, 0.75, 0.15, 0.95, 0., -0.35, 1.25), approach=0.045))
                self.move(self.move_by_displacement(right, z=0.075, move_axis="arm"))
                self.move(self.back_to_origin(right))
                if not self.plan_success:
                    return
                self.delay(30)
                if bottle.get_pose().to_transformation_matrix()[2, 1] < 0.96:
                    raise UnStableError("Bottle tipped during the handover")
                return self._origami_discard(bottle, left)
            # Keep the receiving fingers clear of the neck grasp.
            middle = np.array([0.025, -0.045, 0.80])
            # Turn the giving wrist towards the midline while keeping the
            # bottle upright. The receiving hand comes in below the neck.
            hold_arm, hold = self._origami_upright_place(
                bottle, right, middle, (0.55, 0.7, 0.4, 0.85, 0.25), approach=0.025)
            self.move((hold_arm, hold[:2]))
            if not self.plan_success:
                return
            pinch(left, bottle.get_pose().p + [0., 0., 0.057], 0.18, 0.90, 0.012)
            self.move(self.open_gripper(right))
            self.move(self.move_by_displacement(right, x=0.065, y=-0.04))
            self.move(self.back_to_origin(right))
        if not self.plan_success:
            return
        # Carry the base over the near rim before lowering into the bin.
        target = self.dustbin.get_pose().p + [0.05, -0.065, 0.795]
        if self.robot_type == "origami-v2":
            # Keep the three releases apart inside the near side of the bin.
            deposited = sum(b.get_pose().p[2] < 0.7 for b in self.bottles)
            target[:2] = [(-0.34, -0.07), (-0.34, -0.17), (-0.34, 0.03)][min(deposited, 2)]
        turn = 1.25 if arm == right else 0.55
        side, route = self._origami_upright_place(
            bottle, left, target, [turn + d for d in (0., -0.25, 0.25, -0.5, 0.5)], approach=0.025)
        self.move((side, route[:2]))
        if not self.plan_success:
            return
        # Pivot about the measured base so that lowering the wrist does not
        # swing the bottle into the rim. Screen the deeper routes first.
        ee = np.asarray(self.get_arm_pose(left))
        base = bottle.get_pose().p
        if np.linalg.norm(base - target) > 0.05:
            raise UnStableError("Bottle slipped during transfer to the bin")
        frame = t3d.quaternions.quat2mat(ee[3:])
        poses = []
        if self.robot_type == "origami-v2":
            # Turn around the base to lower the bottle as far as the
            # shoulder and the rim allow before releasing.
            for depth in (0.44, 0.435, 0.42, 0.40, 0.38, 0.36, 0.34, 0.32, 0.30, 0.28):
                for pitch in (0., 0.16, 0.30):
                    turn = t3d.axangles.axangle2mat(frame[:, 1], pitch)
                    wrist = base + turn @ (ee[:3] - base) - [0., 0., depth]
                    poses.append(wrist.tolist() + t3d.quaternions.mat2quat(turn @ frame).tolist())
        for depth in (0.27, 0.23, 0.19, 0.16, 0.13, 0.10, 0.075, 0.05):
            for pitch in (0., 0.18, 0.35):
                turn = t3d.axangles.axangle2mat(frame[:, 1], pitch)
                wrist = base + turn @ (ee[:3] - base) - [0., 0., depth]
                poses.append(wrist.tolist() + t3d.quaternions.mat2quat(turn @ frame).tolist())
        for start in range(0, len(poses), 10):
            batch = poses[start:start + 10]
            if not self.need_plan:
                lower = batch[0]
                break
            tools = [self.robot._trans_from_gripper_to_endlink(p, left) for p in batch]
            valid = self.robot.left_planner.reachable(tools)
            if any(valid):
                lower = batch[np.argmax(valid)]
                break
        else:
            raise UnStableError("No reachable lowering pose inside the bin")
        self.move(self.move_to_pose(left, lower))
        self.move(self.open_gripper(left))
        self.move(self.move_to_pose(left, ee))
        self.move(self.back_to_origin(left))

    def play_once(self):
        # Sort bottles based on their x and y coordinates
        bottle_lst = sorted(self.bottles, key=lambda x: [x.get_pose().p[0] > 0, x.get_pose().p[1]])

        for i in range(self.bottle_num):
            # A failed prior motion leaves no actions to offset for the next grasp.
            if self.robot_type == "origami-v2" and not self.plan_success:
                break
            bottle = bottle_lst[i]
            # Determine which arm to use based on bottle's x position
            arm_tag = ArmTag("left" if bottle.get_pose().p[0] < 0 else "right")

            if self.robot_type == "origami-v2":
                self._origami_discard(bottle, arm_tag)
                continue

            delta_dis = 0.06

            # Define end position for left arm
            left_end_action = Action("left", "move", [-0.35, -0.1, 0.93, 0.65, -0.25, 0.25, 0.65])

            if arm_tag == "left":
                # Grasp the bottle with left arm
                self.move(self.grasp_actor(bottle, arm_tag=arm_tag, pre_grasp_dis=0.1))
                # Move left arm up
                self.move(self.move_by_displacement(arm_tag, z=0.1))
                # Move left arm to end position
                self.move((ArmTag("left"), [left_end_action]))
            else:
                # Grasp the bottle with right arm while moving left arm to origin
                right_action = self.grasp_actor(bottle, arm_tag=arm_tag, pre_grasp_dis=0.1)
                right_action[1][0].target_pose[2] += delta_dis
                right_action[1][1].target_pose[2] += delta_dis
                self.move(right_action, self.back_to_origin("left"))
                # Move right arm up
                self.move(self.move_by_displacement(arm_tag, z=0.1))
                # Place the bottle at middle position with right arm
                self.move(
                    self.place_actor(
                        bottle,
                        target_pose=self.right_middle_pose,
                        arm_tag=arm_tag,
                        functional_point_id=0,
                        pre_dis=0.0,
                        dis=0.0,
                        is_open=False,
                        constrain="align",
                    ))
                # Grasp the bottle with left arm (adjusted height)
                left_action = self.grasp_actor(bottle, arm_tag="left", pre_grasp_dis=0.1)
                left_action[1][0].target_pose[2] -= delta_dis
                left_action[1][1].target_pose[2] -= delta_dis
                self.move(left_action)
                # Open right gripper
                self.move(self.open_gripper(ArmTag("right")))
                # Move left arm to end position while moving right arm to origin
                self.move((ArmTag("left"), [left_end_action]), self.back_to_origin("right"))
            # Open left gripper
            self.move(self.open_gripper("left"))

        self.info["info"] = {
            "{A}": f"114_bottle/base{self.bottle_id[0]}",
            "{B}": f"114_bottle/base{self.bottle_id[1]}",
            "{C}": f"114_bottle/base{self.bottle_id[2]}",
            "{D}": f"011_dustbin/base0",
        }
        return self.info

    def stage_reward(self):
        taget_pose = [-0.45, 0]
        eps = np.array([0.221, 0.325])
        reward = 0
        reward_step = 1 / 3
        for i in range(self.bottle_num):
            bottle_pose = self.bottles[i].get_pose().p
            if (np.all(np.abs(bottle_pose[:2] - taget_pose) < eps) and bottle_pose[2] > 0.2 and bottle_pose[2] < 0.7):
                reward += reward_step
        return reward

    def check_success(self):
        taget_pose = [-0.45, 0]
        eps = np.array([0.221, 0.325])
        for i in range(self.bottle_num):
            bottle_pose = self.bottles[i].get_pose().p
            if (np.all(np.abs(bottle_pose[:2] - taget_pose) < eps) and bottle_pose[2] > 0.2 and bottle_pose[2] < 0.7):
                continue
            return False
        return True
