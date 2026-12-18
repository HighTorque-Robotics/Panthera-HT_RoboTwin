import math

import numpy as np
import sapien

from ._base_task import Base_Task
from .utils import ArmTag, UnStableError, create_actor, create_box, rand_pose


class move_pillbottle_pad_enhanced(Base_Task):

    def setup_demo(self, **kwags):
        # World-coordinate sampling bounds in meters.
        self.pillbottle_x_lim = np.asarray(kwags.get("pillbottle_x_lim", [-0.25, 0.25]), dtype=float)
        self.pillbottle_y_lim = np.asarray(kwags.get("pillbottle_y_lim", [-0.25, 0.25]), dtype=float)
        self.panthera_pad_x_lim = np.asarray(kwags.get("panthera_pad_x_lim", [-0.25, 0.25]), dtype=float)
        self.panthera_pad_y_lim = np.asarray(kwags.get("panthera_pad_y_lim", [-0.35, 0.15]), dtype=float)
        for name in ("pillbottle_x_lim", "pillbottle_y_lim", "panthera_pad_x_lim", "panthera_pad_y_lim"):
            limits = getattr(self, name)
            if (limits.shape != (2,) or not np.isfinite(limits).all()
                    or limits[0] > limits[1]):
                raise ValueError(f"{name} must be an ordered pair of finite coordinates")
        self.lying_prob = float(kwags.get("pillbottle_lying_prob", 0.0))
        if not 0 <= self.lying_prob <= 1:
            raise ValueError("pillbottle_lying_prob must be between 0 and 1")
        self.lying_yaw_range = np.asarray(kwags.get("pillbottle_lying_yaw_range_deg", [0, 360]), dtype=float)
        if (self.lying_yaw_range.shape != (2,) or not np.isfinite(self.lying_yaw_range).all()
                or self.lying_yaw_range[0] > self.lying_yaw_range[1]):
            raise ValueError("pillbottle_lying_yaw_range_deg must be an ordered pair of finite angles")
        self.spawn_clearance = float(kwags.get("pillbottle_spawn_clearance_m", 0.001))
        if not math.isfinite(self.spawn_clearance) or self.spawn_clearance < 0:
            raise ValueError("pillbottle_spawn_clearance_m must be finite and nonnegative")
        self.single_arm_mode = kwags.get("arm_mode") == "single"
        self.panthera_mode = bool(kwags.get("panthera_mode", False))
        self.task_grasp_dis = float(kwags.get("task_grasp_dis", 0))
        self.place_pre_dis = float(kwags.get("panthera_place_pre_dis", 0.05))
        if kwags.get("panthera_grasp_mode", "default") != "default":
            raise ValueError("Only panthera_grasp_mode=default is supported")
        if float(kwags.get("panthera_place_lateral_offset", 0)) != 0:
            raise ValueError("Direct placement requires panthera_place_lateral_offset=0")
        self.panthera_side_contact_height = float(kwags.get("panthera_side_contact_height", 0.9))
        self.panthera_side_candidate_skip = int(kwags.get("panthera_side_candidate_skip", 1))
        super()._init_task_env_(**kwags)
        pose = self.pillbottle.get_pose()
        if self.bottle_lying:
            bottle_bounds = self.bottle_body.compute_global_aabb_tight()
            if (abs(pose.to_transformation_matrix()[2, 1]) > math.sin(math.radians(15))
                    or np.any(bottle_bounds[0, :2] < self.table_bounds[0, :2])
                    or np.any(bottle_bounds[1, :2] > self.table_bounds[1, :2])
                    or abs(bottle_bounds[0, 2] - self.table_bounds[1, 2]) > 0.005
                    or self._pad_overlaps_bottle(self.pad.get_pose().p, bottle_bounds)):
                raise UnStableError("Pill bottle did not settle on its side in the sampled workspace")
        if self.lying_prob > 0:
            self.info["pillbottle_initial"] = {
                "lying": self.bottle_lying,
                "sampled_yaw_deg": self.lying_yaw_deg,
                "position": pose.p.tolist(),
                "quaternion_wxyz": pose.q.tolist(),
            }
        self.active_arm_side = (
            "left"
            if self.single_arm_mode
            else ("right" if self.pillbottle.get_pose().p[0] > 0 else "left")
        )

    def choose_best_pose(self, res_pose, center_pose, arm_tag=None):
        """Select a physically safer Panthera grasp candidate for side contacts."""
        if not self.panthera_mode:
            return super().choose_best_pose(res_pose, center_pose, arm_tag)
        if not self.plan_success:
            return [-1, -1, -1, -1, -1, -1, -1]

        target_lst = self.robot.create_target_pose_list(res_pose, center_pose, arm_tag)
        if arm_tag == "left":
            traj_lst = self.robot.left_plan_multi_path(target_lst)
        elif arm_tag == "right":
            traj_lst = self.robot.right_plan_multi_path(target_lst)
        else:
            raise ValueError(f"Invalid arm tag: {arm_tag}")

        successful = [
            index for index, status in enumerate(traj_lst["status"])
            if status == "Success"
        ]
        if not successful:
            return None

        # The first valid side pose can push the bottle before the fingers close.
        candidate_index = successful[0]
        if (
            float(center_pose[2]) < self.panthera_side_contact_height
            and self.panthera_side_candidate_skip > 0
        ):
            candidate_index = successful[min(
                self.panthera_side_candidate_skip,
                len(successful) - 1,
            )]
        return target_lst[candidate_index]

    @staticmethod
    def _pad_overlaps_bottle(pad_position, bottle_bounds):
        # The pad extends 4 cm from its center on each horizontal axis.
        xy = pad_position[:2]
        return (np.all(xy + 0.04 >= bottle_bounds[0, :2])
                and np.all(xy - 0.04 <= bottle_bounds[1, :2]))

    def _position_lying_bottle(self):
        # Use the actual scaled collision shapes; the model origin is near the bottle bottom.
        entity = self.pillbottle.actor
        self.bottle_body = entity.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        self.table_bounds = self.table.find_component_by_type(
            sapien.physx.PhysxRigidStaticComponent
        ).compute_global_aabb_tight()
        pose = entity.get_pose()
        bounds = self.bottle_body.compute_global_aabb_tight()
        position = pose.p.copy()
        low = np.maximum(
            [self.pillbottle_x_lim[0], self.pillbottle_y_lim[0]],
            self.table_bounds[0, :2] - (bounds[0, :2] - position[:2]),
        )
        high = np.minimum(
            [self.pillbottle_x_lim[1], self.pillbottle_y_lim[1]],
            self.table_bounds[1, :2] - (bounds[1, :2] - position[:2]),
        )
        if np.any(low > high):
            raise UnStableError("No on-table spawn position for this bottle orientation")
        if np.any(position[:2] < low) or np.any(position[:2] > high):
            position[:2] = np.random.uniform(low, high)
        position[2] += self.table_bounds[1, 2] + self.spawn_clearance - bounds[0, 2]
        entity.set_pose(sapien.Pose(position, pose.q))
        return self.bottle_body.compute_global_aabb_tight()

    def load_actors(self):
        rand_pos = rand_pose(
            xlim=self.pillbottle_x_lim,
            ylim=self.pillbottle_y_lim,
            qpos=[0.5, 0.5, 0.5, 0.5],
            rotate_rand=False,
        )
        self.pillbottle_id = np.random.choice([1, 2, 3, 4, 5], 1)[0]
        # At probability zero the existing upright dataset keeps its original seed sequence.
        self.bottle_lying = self.lying_prob > 0 and np.random.random() < self.lying_prob
        self.lying_yaw_deg = None
        if self.bottle_lying:
            self.lying_yaw_deg = float(np.random.uniform(*self.lying_yaw_range))
            half_yaw = math.radians(self.lying_yaw_deg) / 2
            # Local +Y points towards the cap; yaw zero points towards world +Y.
            rand_pos.q = [math.cos(half_yaw), 0, 0, math.sin(half_yaw)]
        self.pillbottle = create_actor(
            scene=self,
            pose=rand_pos,
            modelname="080_pillbottle",
            convex=True,
            model_id=self.pillbottle_id,
        )
        self.pillbottle.set_mass(0.05)
        bottle_bounds = self._position_lying_bottle() if self.bottle_lying else None
        bottle_xy = self.pillbottle.get_pose().p[:2]

        # Sample the pad independently of the bottle's side of the robot.
        for _ in range(100):
            target_rand_pose = rand_pose(
                xlim=self.panthera_pad_x_lim if self.panthera_mode else [-0.25, 0.25],
                ylim=self.panthera_pad_y_lim if self.panthera_mode else [-0.35, 0.15],
                qpos=[1, 0, 0, 0],
                rotate_rand=False,
            )
            if np.linalg.norm(target_rand_pose.p[:2] - bottle_xy) < 0.1:
                continue
            if bottle_bounds is None or not self._pad_overlaps_bottle(target_rand_pose.p, bottle_bounds):
                break
        else:
            raise UnStableError("Could not sample a pad clear of the pill bottle")
        half_size = [0.04, 0.04, 0.0005]
        self.pad = create_box(
            scene=self,
            pose=target_rand_pose,
            half_size=half_size,
            color=(0, 0, 1),
            name="box",
            is_static=True,
        )
        if self.bottle_lying:
            self.prohibited_area.append(np.r_[bottle_bounds[0, :2] - 0.05, bottle_bounds[1, :2] + 0.05].tolist())
        else:
            self.add_prohibit_area(self.pillbottle, padding=0.05)
        self.add_prohibit_area(self.pad, padding=0.1)

    def _origami_upright_transfer(self, arm):
        from .utils import Action, t3d

        start = self.pillbottle.get_pose().p
        pad = np.asarray(self.pad.get_functional_point(1)[:3])
        shoulder = getattr(self.robot, f"{arm}_arm_joints")[1].global_pose.p
        delta, end = start - shoulder, pad - shoulder
        radial = np.arctan2(delta[1], delta[0])
        pad_yaw = np.arctan2(end[1], end[0])
        reach = 0.12 - getattr(self.robot, f"{arm}_gripper_bias") - 0.018

        def pose(point, pitch, yaw, back=0., lift=0.):
            frame = t3d.euler.euler2mat(0, pitch, yaw)
            wrist = point + [0., 0., 0.112 + lift] - (reach + back) * frame[:, 0]
            return wrist.tolist() + t3d.quaternions.mat2quat(frame).tolist()

        def routes():
            if self.robot_type == "origami-v2":
                if self.pillbottle_id in (1, 3, 5) and pad[1] < -0.15:
                    # Grip the slender body below the shoulder on short carries.
                    for pitch in (0.45, 0.65, 0.85, 1.05):
                        for yaw in (radial, radial + 0.45, radial - 0.45, np.pi / 2):
                            for dest in (yaw, pad_yaw):
                                if abs(dest - yaw) <= 2.1:
                                    yield [pose(start, pitch, yaw, back=0.045, lift=-0.026),
                                           pose(start, pitch, yaw, lift=-0.026),
                                           pose(start, pitch, yaw, lift=0.009),
                                           pose(pad, pitch, dest, lift=0.009),
                                           pose(pad, pitch, dest, lift=-0.023)]
                if self.pillbottle_id in (2, 4) or pad[1] < -0.15:
                    # The wider bottle shoulders can catch an open fingertip.
                    # Approach the narrower cap from above and lift only 35 mm.
                    for pitch in (1.55, 1.3, 1.1, 0.9):
                        for yaw in (radial, np.pi / 2, radial + 0.6, radial - 0.6):
                            for dest in (yaw, pad_yaw):
                                if abs(dest - yaw) <= 2.1:
                                    yield [pose(start, pitch, yaw, back=0.05, lift=0.024),
                                           pose(start, pitch, yaw, lift=0.024),
                                           pose(start, pitch, yaw, lift=0.059),
                                           pose(pad, pitch, dest, lift=0.059),
                                           pose(pad, pitch, dest, lift=0.027)]
            # Steeper entry near the torso. Farther away, extend radially.
            pitches = (0.45, 0.65, 0.85, 1.05, 1.25) if start[1] > 0.04 else (1.15, 0.95, 0.75, 0.55, 1.35)
            for pitch in pitches:
                for yaw in (radial, np.pi / 2, radial + 0.4, radial - 0.4):
                    for dest in (yaw, pad_yaw):
                        if abs(dest - yaw) > 1.55:
                            continue
                        yield [pose(start, pitch, yaw, back=0.065), pose(start, pitch, yaw),
                               pose(start, pitch, yaw, lift=0.065), pose(pad, pitch, dest, lift=0.065),
                               pose(pad, pitch, dest, lift=0.005)]

            # For cross-body transfers the pad can demand a different yaw
            # even at the same pitch. Shorten entry while preserving the lift.
            for pitch in (0.25, 0.6, 0.95, 1.35, 1.55):
                for yaw in (radial, radial + 0.55, radial - 0.55, np.pi / 2):
                    for dest in (pad_yaw, np.pi / 2, pad_yaw + 0.55, pad_yaw - 0.55):
                        if abs(dest - yaw) <= 2.1:
                            yield [pose(start, pitch, yaw, back=0.04), pose(start, pitch, yaw),
                                   pose(start, pitch, yaw, lift=0.065), pose(pad, pitch, dest, lift=0.065),
                                   pose(pad, pitch, dest, lift=0.005)]

            if self.robot_type == "origami-v2" and self.task_name == "move_pillbottle_pad_enhanced":
                # Try a higher neck grasp and a shorter lift. Test the two
                # ends separately since a standing bottle is free to yaw.
                planner = getattr(self.robot, f"{arm}_planner")
                for pitch in (0.35, 0.58, 0.8, 1.05, 1.35, 1.55):
                    for flip in (False, True):
                        for yaw in (radial, radial + 0.5, radial - 0.5, np.pi / 2):
                            entry = [pose(start, pitch, yaw, back=0.04, lift=0.014),
                                     pose(start, pitch, yaw, lift=0.014), pose(start, pitch, yaw, lift=0.049)]
                            if flip:
                                entry = [self.robot._flip_gripper_pose_x180(p) for p in entry]
                            if not all(planner.reachable([self.robot._trans_from_gripper_to_endlink(p, arm)
                                                          for p in entry])):
                                continue
                            for dest in (pad_yaw, pad_yaw + 0.5, pad_yaw - 0.5, pad_yaw + 1., pad_yaw - 1., yaw):
                                if abs(dest - yaw) > 2.1:
                                    continue
                                drop = [pose(pad, pitch, dest, lift=h) for h in (0.049, 0.019)]
                                if flip:
                                    drop = [self.robot._flip_gripper_pose_x180(p) for p in drop]
                                yield entry + drop

                if self.robot_type == "origami-v2":
                    # Near the torso an oblique wrist can reach the near side
                    # of the pad without rolling the bottle during transport.
                    near = pad.copy()
                    near[:2] -= 0.014 * end[:2] / max(np.linalg.norm(end[:2]), 0.01)
                    for pitch in (0.15, 0.45, 0.85, 1.25, 1.6, 1.85):
                        for yaw in (radial, np.pi / 2, radial + 0.85, radial - 0.85):
                            entry = [pose(start, pitch, yaw, back=0.035),
                                     pose(start, pitch, yaw), pose(start, pitch, yaw, lift=0.035)]
                            if not all(planner.reachable([self.robot._trans_from_gripper_to_endlink(p, arm)
                                                          for p in entry])):
                                continue
                            for offset in (0., 0.7, -0.7, 1.4, -1.4, 2., -2.):
                                dest = pad_yaw + offset
                                if abs(math.remainder(dest - yaw, 2 * np.pi)) < 2.4:
                                    yield entry + [pose(near, pitch, dest, lift=h) for h in (0.035, 0.003)]

        # Replay consumes the saved joint paths in the same order, without IK.
        for route in routes():
            if not self.need_plan:
                break
            tools = [self.robot._trans_from_gripper_to_endlink(p, arm) for p in route]
            if all(getattr(self.robot, f"{arm}_planner").reachable(tools)):
                break
        else:
            raise UnStableError("No reachable upright bottle and pad pose pair")
        self.move((arm, [
            Action(arm, "move", target_pose=route[0]),
            Action(arm, "move", target_pose=route[1], constraint_pose=[1, 1, 1, 0, 0, 0]),
            Action(arm, "close"),
        ]))
        lift, minimum = 0.065, 0.045
        if self.robot_type == "origami-v2" and self.task_name == "move_pillbottle_pad_enhanced":
            lift = round(route[2][2] - route[1][2], 4)
            minimum = 0.022 if lift < 0.05 else 0.045
        if self.robot_type == "origami-v2":
            if np.linalg.norm(self.pillbottle.get_pose().p[:2] - start[:2]) > 0.045:
                self.plan_success = False
                return
            grasp_z = self.get_arm_pose(arm)[2]
        self.move(self.move_by_displacement(arm, z=lift))
        if self.robot_type == "origami-v2":
            if not self.need_plan:
                # Replay follows the stored joints, which may correspond to
                # a shorter lift than the first route returned without IK.
                minimum = 0.022 if self.get_arm_pose(arm)[2] - grasp_z < 0.05 else 0.045
        if not self.plan_success or self.pillbottle.get_pose().p[2] - start[2] < minimum:
            self.plan_success = False
            return
        self.move(self.move_to_pose(arm, route[3]))
        self.move(self.move_to_pose(arm, route[4]))
        self.move(self.open_gripper(arm))
        self.delay(40)

    def _transfer_bottle(self, arm_tag):
        # Grasp the pillbottle
        # Approach the bottle neck without pushing the shoulder of the bottle.
        origami = self.robot_type == "origami-v2"
        self.move(self.grasp_actor(self.pillbottle, arm_tag=arm_tag,
                                   pre_grasp_dis=0.065 if origami else 0.06,
                                   grasp_dis=0.01 if origami else self.task_grasp_dis, gripper_pos=0))

        # Lift up the pillbottle by 0.05 meters in z-axis
        self.move(self.move_by_displacement(arm_tag=arm_tag, z=0.05))

        # Get the target pose for placing the pillbottle
        target_pose = self.pad.get_functional_point(1)
        place_args = {}
        if self.bottle_lying and self.need_plan and self.plan_success:
            # Yaw about an upright bottle is free. Point the gripper away from the
            # arm base so the wrist stays on the accessible side of the pad.
            base = (self.robot.left_entity if arm_tag == "left" else self.robot.right_entity).get_root_pose()
            towards_pad = np.array(target_pose[:3]) - base.p
            towards_pad[2] = 0
            ee = self.get_arm_pose(arm_tag)
            approach = sapien.Pose(ee[:3], ee[3:]).to_transformation_matrix()[:3, 0]
            bottle_bottom = self.pillbottle.get_functional_point(0, "matrix")
            place_args = dict(constrain="align", actor_axis=bottle_bottom[:3, :3].T @ approach,
                              align_axis=towards_pad)
        # Place the pillbottle at the target pose
        self.move(
            self.place_actor(self.pillbottle,
                             arm_tag=arm_tag,
                             target_pose=target_pose,
                             pre_dis=self.place_pre_dis,
                             dis=0,
                             functional_point_id=0,
                             pre_dis_axis='fp',
                             **place_args))

    def play_once(self):
        arm_tag = ArmTag(self.active_arm_side)

        if self.robot_type == "origami-v2":
            if not self.bottle_lying and not self.single_arm_mode:
                start_x = self.pillbottle.get_pose().p[0]
                pad_x = self.pad.get_pose().p[0]
                if start_x * pad_x < 0 and abs(pad_x) > abs(start_x) + 0.07:
                    arm_tag = arm_tag.opposite

        if self.robot_type == "origami-v2" and not self.bottle_lying:
            self._origami_upright_transfer(arm_tag)
        else:
            self._transfer_bottle(arm_tag)

        self.info["info"] = {
            "{A}": f"080_pillbottle/base{self.pillbottle_id}",
            "{a}": "robot" if self.single_arm_mode else str(arm_tag),
        }
        if self.lying_prob > 0:
            self.info["pillbottle_final_quaternion_wxyz"] = self.pillbottle.get_pose().q.tolist()

        return self.info

    def check_success(self):
        pose = self.pillbottle.get_pose()
        if pose.to_transformation_matrix()[2, 1] < math.cos(math.radians(15)):
            return False
        pillbottle_pos = pose.p
        target_pos = self.pad.get_pose().p
        eps1 = 0.03
        gripper_open = self.robot.is_left_gripper_open()
        if not self.single_arm_mode:
            gripper_open = gripper_open and self.robot.is_right_gripper_open()
        return (np.all(abs(pillbottle_pos[:2] - target_pos[:2]) < np.array([eps1, eps1]))
                and np.abs(pillbottle_pos[2] - (0.741 + self.table_z_bias)) < 0.005
                and gripper_open)
