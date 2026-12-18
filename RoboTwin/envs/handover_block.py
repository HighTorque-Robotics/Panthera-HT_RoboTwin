from ._base_task import Base_Task
from .utils import *
import sapien
import math
from ._GLOBAL_CONFIGS import *


class handover_block(Base_Task):

    def setup_demo(self, **kwags):
        super()._init_task_env_(**kwags)

    def load_actors(self):
        rand_pos = rand_pose(
            xlim=[-0.25, -0.05],
            ylim=[0, 0.25],
            zlim=[0.842],
            qpos=[0.981, 0, 0, 0.195],
            rotate_rand=True,
            rotate_lim=[0, 0, 0.2],
        )
        self.box = create_box(
            scene=self,
            pose=rand_pos,
            half_size=(0.03, 0.03, 0.1),
            color=(1, 0, 0),
            name="box",
            boxtype="long",
        )

        rand_pos = rand_pose(
            xlim=[0.1, 0.25],
            ylim=[0.15, 0.2],
        )

        self.target_box = create_box(
            scene=self,
            pose=rand_pos,
            half_size=(0.05, 0.05, 0.005),
            color=(0, 0, 1),
            name="target_box",
            is_static=True,
        )

        self.add_prohibit_area(self.box, padding=0.1)
        self.add_prohibit_area(self.target_box, padding=0.1)
        self.block_middle_pose = [0, 0.0, 0.9, 0, 1, 0, 0]

    def _origami_handover(self):
        left, right = ArmTag("left"), ArmTag("right")

        def pinch(arm, center, pitch, yaw, insertion):
            frame = t3d.euler.euler2mat(0, pitch, yaw)
            bias = getattr(self.robot, f"{arm}_gripper_bias")

            def pose(distance):
                wrist = center - (0.12 - bias + distance) * frame[:, 0]
                return wrist.tolist() + t3d.quaternions.mat2quat(frame).tolist()

            if self.robot_type == "origami-v2":
                # Leave room for the 60 mm shaft instead of driving the fingers
                # against the full spring preload throughout the handover.
                return arm, [
                    Action(arm, "move", target_pose=pose(0.07)),
                    Action(arm, "move", target_pose=pose(-insertion), constraint_pose=[1, 1, 1, 0, 0, 0]),
                    Action(arm, "close", target_gripper_pos=0.20 if arm == left else 0.12),
                ]
            return arm, [
                Action(arm, "move", target_pose=pose(0.07)),
                Action(arm, "move", target_pose=pose(-insertion), constraint_pose=[1, 1, 1, 0, 0, 0]),
                Action(arm, "close"),
            ]

        # Reach the high end of the standing block along the shoulder radius.
        top = self.box.get_pose().p + [0, 0, 0.08]
        radial = top - self.robot.left_arm_joints[1].global_pose.p
        self.move(pinch(left, top, 0.30, np.arctan2(radial[1], radial[0]), 0.004))
        self.move(self.move_by_displacement(left, y=-min(0.1, top[1] + 0.025), z=0.065))
        if not self.plan_success:
            return self.info
        if self.box.get_pose().p[2] < top[2] - 0.04:
            raise UnStableError("Standing block slipped before handover")
        # Pivot about the held block so that even a far-left pickup presents
        # the wrist from the left at handover, leaving space for the right arm.
        ee = self.get_arm_pose(left)
        frame = t3d.quaternions.quat2mat(ee[3:])
        turn = t3d.euler.euler2mat(0, 0, 1.08 - np.arctan2(frame[1, 0], frame[0, 0]))
        wrist = [-0.012, 0.005, 0.925] + turn @ (ee[:3] - self.box.get_pose().p)
        self.move(self.move_to_pose(left, wrist.tolist() + t3d.quaternions.mat2quat(turn @ frame).tolist()))
        if not self.plan_success:
            return self.info

        # Track the actual lower end and approach it from the opposite side.
        block = self.box.get_pose().to_transformation_matrix()
        # Keep the receiving fingers below the giver's knuckles. Check the
        # actual peer pose before committing to a side of the block.
        center = block[:3, 3] - 0.045 * block[:3, 2]
        # Align the jaws with a flat face to keep the corners out of the pads.
        angle = np.arctan2(block[1, 0], block[0, 0])
        face = angle + round((2.55 - angle) / (np.pi / 2)) * np.pi / 2
        for yaw in (face, face - 0.12, 2.5, 2.35, 2.20):
            receive = pinch(right, center, 0.15, yaw, 0.005)
            if not self.need_plan or all(self.robot.right_planner.reachable([
                    self.robot._trans_from_gripper_to_endlink(step.target_pose, right)
                    for step in receive[1][:2]])):
                break
        receive[1][1].args.pop("constraint_pose", None)
        self.move(receive)
        self.move(self.open_gripper(left, pos=0.88))
        self.move(self.move_by_displacement(left, z=0.055))
        self.move(self.back_to_origin(left))
        self.move(self.open_gripper(left))

        if not self.plan_success:
            return self.info
        if self.box.get_pose().p[2] < 0.89:
            raise UnStableError("Receiving hand lost the block")

        # The low receiving grasp cannot reach the distant support while
        # keeping the block upright. Set it down on the right and regrasp
        # near its top before carrying it the rest of the way.
        stage = np.array([0.125, -0.025, 0.846 + self.table_z_bias])
        # A low grip can allow the block to lean as the giver withdraws.
        # Correct the measured lean before opening so the base lands flat.
        block = self.box.get_pose().to_transformation_matrix()
        upright = get_align_matrix(block[:3, 2], [0., 0., 1.])
        ee = self.get_arm_pose(right)
        turn = t3d.euler.euler2mat(0, 0, -0.55) @ upright
        if self.robot_type == "origami-v2":
            # Check touchdown as well as transfer height. A feasible high
            # wrist pose alone can leave the lower contact outside reach.
            # A slight residual tilt is stable on the 60 mm base. Correcting
            # all the lean can put the palm below the tabletop.
            frame = t3d.quaternions.quat2mat(ee[3:])
            choices = []
            for pitch in (0., 0.07, 0.14, 0.20):
                adjust = t3d.axangles.axangle2mat((upright @ frame)[:, 1], pitch) @ upright
                for yaw in (-0.55, -0.72, -0.40, -0.86):
                    rotation = t3d.euler.euler2mat(0, 0, yaw) @ adjust
                    orientation = t3d.quaternions.mat2quat(rotation @ frame)
                    for dy in (0., -0.035):
                        location = stage + [0., dy, 0.004 + 0.03 * np.sin(pitch)]
                        point = location + rotation @ (ee[:3] - block[:3, 3])
                        poses = [np.r_[point + [0, 0, dz], orientation] for dz in (0.055, 0.)]
                        if not self.need_plan or all(self.robot.right_planner.reachable([
                                self.robot._trans_from_gripper_to_endlink(p, right) for p in poses])):
                            choices.append((rotation, location))
                            break
                    if choices:
                        break
                if choices:
                    turn, stage = choices[0]
                    break
        wrist = stage + turn @ (ee[:3] - block[:3, 3])
        quat = t3d.quaternions.mat2quat(turn @ t3d.quaternions.quat2mat(ee[3:])).tolist()
        for dz in (0.055, 0.):
            self.move(self.move_to_pose(right, (wrist + [0., 0., dz]).tolist() + quat))
        self.move(self.open_gripper(right))
        self.move(self.move_by_displacement(right, z=0.08, move_axis="arm"))
        if not self.plan_success:
            return self.info
        self.delay(25)
        block = self.box.get_pose().to_transformation_matrix()
        if block[2, 2] < 0.95:
            raise UnStableError("Block tipped while changing grasp height")
        top = block[:3, 3] + 0.073 * block[:3, 2]
        angle = np.arctan2(block[1, 0], block[0, 0])
        face = angle + round((1.72 - angle) / (np.pi / 2)) * np.pi / 2
        self.move(pinch(right, top, 0.30, face, 0.006))
        self.move(self.move_by_displacement(right, z=0.058))
        if not self.plan_success:
            return self.info

        # Respect the offset between the right wrist and the block as it turns.
        ee = self.get_arm_pose(right)
        offset = t3d.quaternions.quat2mat(ee[3:]).T @ (self.box.get_functional_point(0, "pose").p - ee[:3])
        # Approach the near half of the support and screen both heights.
        goal = self.target_box.get_functional_point(1, "pose").p + [0, -0.014, 0.012]
        shoulder = self.robot.right_arm_joints[1].global_pose.p
        radial = np.arctan2(goal[1] - shoulder[1], goal[0] - shoulder[0])
        for delta in (0., 0.10, -0.10, 0.20, -0.20):
            yaw = radial + delta
            orientation = t3d.euler.euler2mat(0, 0.30, yaw)
            quat = t3d.quaternions.mat2quat(orientation).tolist()
            wrist = goal - orientation @ offset
            targets = [(wrist + [0, 0, dz]).tolist() + quat for dz in (0.035, 0.)]
            if not self.need_plan or all(self.robot.right_planner.reachable([
                    self.robot._trans_from_gripper_to_endlink(p, right) for p in targets])):
                break
        for target in targets:
            self.move(self.move_to_pose(right, target))
        self.move(self.open_gripper(right))
        self.delay(30)
        return self.info

    def play_once(self):
        if self.robot_type == "origami-v2":
            return self._origami_handover()

        # Determine which arm to use for grasping based on box position
        grasp_arm_tag = ArmTag("left" if self.box.get_pose().p[0] < 0 else "right")
        # The other arm will be used for placing
        place_arm_tag = grasp_arm_tag.opposite

        # Grasp the box with the selected arm
        self.move(
            self.grasp_actor(
                self.box,
                arm_tag=grasp_arm_tag,
                pre_grasp_dis=0.07,
                grasp_dis=0.0,
                contact_point_id=[0, 1, 2, 3],
            ))
        # Lift the box up
        self.move(self.move_by_displacement(grasp_arm_tag, z=0.1))
        # Place the box at initial position [0, 0., 0.9, 0, 1, 0, 0]
        self.move(
            self.place_actor(
                self.box,
                target_pose=self.block_middle_pose,
                arm_tag=grasp_arm_tag,
                functional_point_id=0,
                pre_dis=0,
                dis=0,
                is_open=False,
                constrain="free",
            ))

        # Grasp the box again with the other arm (for repositioning)
        self.move(
            self.grasp_actor(
                self.box,
                arm_tag=place_arm_tag,
                pre_grasp_dis=0.07,
                grasp_dis=0.0,
                contact_point_id=[4, 5, 6, 7],
            ))
        # Open the original grasping arm's gripper
        self.move(self.open_gripper(grasp_arm_tag))
        # Move the original arm up to release the box
        self.move(self.move_by_displacement(grasp_arm_tag, z=0.1, move_axis="arm"))
        # Perform two actions simultaneously:
        # 1. Return the original arm to its origin position
        # 2. Place the box at the target's functional point with precise alignment
        self.move(
            self.back_to_origin(grasp_arm_tag),
            self.place_actor(
                self.box,
                target_pose=self.target_box.get_functional_point(1, "pose"),
                arm_tag=place_arm_tag,
                functional_point_id=0,
                pre_dis=0.05,
                dis=0.,
                constrain="align",
                pre_dis_axis="fp",
            ),
        )

        return self.info

    def check_success(self):
        box_pos = self.box.get_functional_point(0, "pose").p
        target_pose = self.target_box.get_functional_point(1, "pose").p
        eps = [0.03, 0.03]
        return (np.all(np.abs(box_pos[:2] - target_pose[:2]) < eps) and abs(box_pos[2] - target_pose[2]) < 0.01
                and self.is_right_gripper_open())
