import sapien
from ._base_task import Base_Task
from .utils import *
from ._GLOBAL_CONFIGS import *


class scan_object(Base_Task):

    def setup_demo(self, **kwags):
        super()._init_task_env_(**kwags)

    def load_actors(self):
        tag = np.random.randint(2)
        if tag == 0:
            scanner_x_lim = [-0.25, -0.05]
            object_x_lim = [0.05, 0.25]
        else:
            scanner_x_lim = [0.05, 0.25]
            object_x_lim = [-0.25, -0.05]
        scanner_pose = rand_pose(
            xlim=scanner_x_lim,
            ylim=[-0.15, -0.05],
            qpos=[0, 0, 0.707, 0.707],
            rotate_rand=True,
            rotate_lim=[0, 1.2, 0],
        )
        self.scanner_id = np.random.choice([0, 1, 2, 3, 4], 1)[0]
        self.scanner = create_actor(
            scene=self.scene,
            pose=scanner_pose,
            modelname="024_scanner",
            convex=True,
            model_id=self.scanner_id,
        )

        object_pose = rand_pose(
            xlim=object_x_lim,
            ylim=[-0.2, 0.0],
            qpos=[0.5, 0.5, 0.5, 0.5],
            rotate_rand=True,
            rotate_lim=[0, 1.2, 0],
        )
        self.object_id = np.random.choice([0, 1, 2, 3, 4, 5], 1)[0]
        self.object = create_actor(
            scene=self.scene,
            pose=object_pose,
            modelname="112_tea-box",
            convex=True,
            model_id=self.object_id,
        )
        self.add_prohibit_area(self.scanner, padding=0.1)
        self.add_prohibit_area(self.object, padding=0.1)
        target_posi = [-0.2, -0.03, 0.2, -0.01]
        self.prohibited_area.append(target_posi)
        self.left_object_target_pose = [-0.03, -0.02, 0.95, 0.707, 0, -0.707, 0]
        self.right_object_target_pose = [0.03, -0.02, 0.95, 0.707, 0, 0.707, 0]

    def play_once(self):
        scanner_arm_tag = ArmTag("left" if self.scanner.get_pose().p[0] < 0 else "right")
        object_arm_tag = scanner_arm_tag.opposite

        if self.robot_type == "origami-v2":
            # Lift the reader away from the midline before reaching into the
            # gap for the box. Approach the latter with light preload first.
            self.move(self.grasp_actor(self.scanner, scanner_arm_tag, pre_grasp_dis=0.08, gripper_pos=0.18))
            side = 1 if scanner_arm_tag == "right" else -1
            self.move(self.move_by_displacement(scanner_arm_tag, x=side * 0.085, z=0.115))
            box = None
            if self.need_plan and self.plan_success and abs(self.object.get_pose().p[0]) < 0.20:
                # In the centre a slanted finger can catch the broad side
                # of the carton. Preflight the vertical lift as well.
                arm = object_arm_tag
                planner = getattr(self.robot, f"{arm}_planner")
                for pitch in (0., 0.18, -0.18, 0.36, -0.36):
                    for _, c in self.object.iter_contact_points("matrix"):
                        frame = c[:3, :3] @ np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
                        frame = frame @ t3d.euler.euler2mat(0, pitch, 0)
                        if frame[2, 0] > -0.8 or abs(frame[2, 1]) > 0.1:
                            continue
                        q = t3d.quaternions.mat2quat(frame)
                        pre, goal = [np.r_[c[:3, 3] - d * frame[:, 0], q] for d in (0.19, 0.127)]
                        lift = goal.copy()
                        lift[2] += 0.095
                        if all(planner.reachable([self.robot._trans_from_gripper_to_endlink(p, arm)
                                                  for p in (pre, goal, lift)])):
                            box = (arm, [Action(arm, "move", target_pose=pre),
                                         Action(arm, "move", target_pose=goal, constraint_pose=[1, 1, 1, 0, 0, 0]),
                                         Action(arm, "close", target_gripper_pos=0.41)])
                            break
                    if box is not None:
                        break
            self.move(box or self.grasp_actor(self.object, object_arm_tag, pre_grasp_dis=0.075,
                                              grasp_dis=0.006, gripper_pos=0.41))
            self.move(self.move_by_displacement(object_arm_tag, z=0.095))
            target = self.right_object_target_pose if object_arm_tag == "right" else self.left_object_target_pose
            self.move(self.place_actor(self.object, arm_tag=object_arm_tag, target_pose=target,
                                       pre_dis=0., dis=0., is_open=False))
            self.move(self.close_gripper(object_arm_tag, pos=0.19))
            self._origami_align_scanner(scanner_arm_tag)
            self.info["info"] = {
                "{A}": f"112_tea-box/base{self.object_id}",
                "{B}": f"024_scanner/base{self.scanner_id}",
                "{a}": str(object_arm_tag),
                "{b}": str(scanner_arm_tag),
            }
            return self.info

        # Move the scanner and object to the gripper
        # Reduce preload on the large rigid box and the narrow scanner handle.
        origami = self.robot_type == "origami-v2"
        opening = 0.18 if origami else 0.0
        self.move(
            self.grasp_actor(self.scanner, arm_tag=scanner_arm_tag, pre_grasp_dis=0.08, gripper_pos=opening),
            self.grasp_actor(self.object, arm_tag=object_arm_tag, pre_grasp_dis=0.08, gripper_pos=opening),
        )
        self.move(
            self.move_by_displacement(arm_tag=scanner_arm_tag, x=0.05 if scanner_arm_tag == "right" else -0.05, z=0.13),
            self.move_by_displacement(arm_tag=object_arm_tag, x=0.05 if object_arm_tag == "right" else -0.05, z=0.13),
        )
        # Get object target pose and place the object
        object_target_pose = (self.right_object_target_pose
                              if object_arm_tag == "right" else self.left_object_target_pose)
        self.move(
            self.place_actor(
                self.object,
                arm_tag=object_arm_tag,
                target_pose=object_target_pose,
                pre_dis=0.0,
                dis=0.0,
                is_open=False,
            ))

        if origami:
            self._origami_align_scanner(scanner_arm_tag)
        else:
            standoff = 0.05
            self.move(
                self.place_actor(
                    self.scanner,
                    arm_tag=scanner_arm_tag,
                    target_pose=self.object.get_functional_point(1),
                    functional_point_id=0,
                    pre_dis=standoff,
                    dis=standoff,
                    pre_dis_axis="grasp",
                    is_open=False,
                ))

        self.info["info"] = {
            "{A}": f"112_tea-box/base{self.object_id}",
            "{B}": f"024_scanner/base{self.scanner_id}",
            "{a}": str(object_arm_tag),
            "{b}": str(scanner_arm_tag),
        }
        return self.info

    def _origami_align_scanner(self, arm):
        if not self.plan_success:
            return
        nominal = self.get_place_pose(self.scanner, arm, self.object.get_functional_point(1),
                                      functional_point_id=0, pre_dis=0.055, pre_dis_axis="fp")
        wrist = self.get_arm_pose(arm)
        sensor = self.scanner.get_functional_point(0, "pose")
        relative = sensor.inv() * sapien.Pose(wrist[:3], wrist[3:])
        reference = sapien.Pose(nominal[:3], nominal[3:]) * relative.inv()
        # Roll about the optical axis, then allow a small oblique scan
        # around the box centre. The beam stays on the same object.
        center = self.object.get_pose().p
        pivot = sapien.Pose(center, reference.q)
        ray = pivot.inv() * reference
        for tilt in (0., 0.18, -0.18, 0.32, -0.32):
            for roll in (0., 0.35, -0.35, 0.7, -0.7, 1.05, -1.05, 1.5, -1.5, np.pi):
                angle = sapien.Pose(q=t3d.euler.euler2quat(0, tilt, roll))
                target = pivot * angle * ray * relative
                pose = target.p.tolist() + target.q.tolist()
                tool = self.robot._trans_from_gripper_to_endlink(pose, arm)
                if not self.need_plan or getattr(self.robot, f"{arm}_planner").reachable([tool])[0]:
                    self.move(self.move_to_pose(arm, pose))
                    return
        # Batch IK can reject marginal poses that the full planner resolves.
        self.move(self.move_to_pose(arm, nominal))

    def check_success(self):
        object_pose = self.object.get_pose().p
        scanner_func_pose = self.scanner.get_functional_point(0)
        target_vec = t3d.quaternions.quat2mat(scanner_func_pose[-4:]) @ np.array([0, 0, -1])
        obj2scanner_vec = scanner_func_pose[:3] - object_pose
        dis = np.sum(target_vec * obj2scanner_vec)
        object_pose1 = object_pose + dis * target_vec
        eps = 0.025
        return (np.all(np.abs(object_pose1 - scanner_func_pose[:3]) < eps) and dis > 0 and dis < 0.07
                and self.is_left_gripper_close() and self.is_right_gripper_close())
