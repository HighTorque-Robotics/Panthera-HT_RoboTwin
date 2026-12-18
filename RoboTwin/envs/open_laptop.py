from ._base_task import Base_Task
from .utils import *
import sapien
import math


class open_laptop(Base_Task):

    def setup_demo(self, is_test=False, **kwags):
        super()._init_task_env_(**kwags)

    def load_actors(self):
        self.model_name = "015_laptop"
        self.model_id = np.random.randint(0, 11)
        self.laptop: ArticulationActor = rand_create_sapien_urdf_obj(
            scene=self,
            modelname=self.model_name,
            modelid=self.model_id,
            xlim=[-0.05, 0.05],
            ylim=[-0.1, 0.05],
            rotate_rand=True,
            rotate_lim=[0, 0, np.pi / 3],
            qpos=[0.7, 0, 0, 0.7],
            fix_root_link=True,
        )
        limit = self.laptop.get_qlimits()[0]
        self.laptop.set_qpos([limit[0] + (limit[1] - limit[0]) * 0.2])
        self.laptop.set_mass(0.01)
        self.laptop.set_properties(1, 0)
        self.add_prohibit_area(self.laptop, padding=0.1)

    def play_once(self):
        face_prod = get_face_prod(self.laptop.get_pose().q, [1, 0, 0], [1, 0, 0])
        arm_tag = ArmTag("left" if face_prod > 0 else "right")
        self.arm_tag = arm_tag

        if self.robot_type == "origami-v2" and self.need_plan:
            grasp = self._origami_lid_grasp(arm_tag)
        else:
            grasp = self.grasp_actor(self.laptop, arm_tag=arm_tag, pre_grasp_dis=0.08, contact_point_id=0)
        self.move(grasp)

        for _ in range(15):
            if self.robot_type == "origami-v2":
                # Follow the moving lid with the current wrist orientation.
                # Re-selecting a side grasp at each angle can flip the wrist.
                ee = getattr(self.robot, f"get_{arm_tag}_ee_pose")()
                tip = getattr(self.robot, f"get_{arm_tag}_tcp_pose")()
                offset = np.subtract(ee[:3], tip[:3])
                contact = np.asarray(self.laptop.get_contact_point(1)[:3])
                # A lateral offset along the hinge stays constant as the lid opens.
                if self.need_plan:
                    contact += self._origami_lid_shift
                # Follow the hinge in smaller increments at the reach boundary.
                for fraction in (1., 0.75, 0.5, 0.35):
                    target = tip[:3] + fraction * (contact - tip[:3]) + offset
                    pose = target.tolist() + list(ee[3:])
                    tool = self.robot._trans_from_gripper_to_endlink(pose, arm_tag)
                    if not self.need_plan or getattr(self.robot, f"{arm_tag}_planner").reachable([tool])[0]:
                        break
                else:
                    # Let the wrist turn toward the hinge when a fixed
                    # orientation reaches a joint limit.
                    frame = t3d.quaternions.quat2mat(ee[3:])
                    for angle in (0.12, -0.12, 0.25, -0.25):
                        rot = t3d.euler.euler2mat(0, 0, angle)
                        pose = np.r_[contact + rot @ offset, t3d.quaternions.mat2quat(rot @ frame)]
                        tool = self.robot._trans_from_gripper_to_endlink(pose, arm_tag)
                        if getattr(self.robot, f"{arm_tag}_planner").reachable([tool])[0]:
                            break
                self.move(self.move_to_pose(arm_tag, pose))
            else:
                # Get target rotation pose
                self.move(
                    self.grasp_actor(
                        self.laptop,
                        arm_tag=arm_tag,
                        pre_grasp_dis=0.0,
                        grasp_dis=0.0,
                        contact_point_id=1,
                    ))
            if not self.plan_success:
                break
            if self.check_success(target=0.5):
                break

        self.info["info"] = {
            "{A}": f"{self.model_name}/base{self.model_id}",
            "{a}": str(arm_tag),
        }
        return self.info

    def _origami_lid_grasp(self, arm):
        if self.robot_type == "origami-v2":
            self._origami_lid_shift = np.zeros(3)
        contact = self.laptop.get_contact_point(0, "matrix")
        initial = contact[:3, :3] @ np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
        # Keep the wrist above the table and preflight both ends, including
        # the raised contact. A reachable approach alone can strand the wrist.
        center = contact[:3, 3] + [0, 0, 0.012]
        pre, goal = self.choose_grasp_pose(self.laptop, arm, pre_dis=0.08, contact_point_id=0)
        planner = getattr(self.robot, f"{arm}_planner")

        def candidates():
            if pre is not None and goal is not None:
                pre[2] += 0.012
                goal[2] += 0.012
                yield pre, goal
            for reach in (0.06, 0.04):
                for pitch in (0., 0.3, -0.3, 0.6, -0.6, 0.9, -0.9, 1.2, -1.2):
                    for roll in (0., np.pi):
                        frame = initial @ t3d.euler.euler2mat(roll, pitch, 0)
                        q = t3d.quaternions.mat2quat(frame).tolist()
                        yield [(center - d * frame[:, 0]).tolist() + q for d in (0.12 + reach, 0.12)]

        for approach, grasp in candidates():
            tools = [self.robot._trans_from_gripper_to_endlink(p, arm) for p in (approach, grasp)]
            if all(planner.reachable(tools)):
                return arm, [Action(arm, "move", target_pose=approach),
                             Action(arm, "move", target_pose=grasp, constraint_pose=[1, 1, 1, 0, 0, 0]),
                             Action(arm, "close")]
        if self.robot_type == "origami-v2":
            # Shift along the front lip while keeping the jaws normal to
            # the display. Test the first opening increment before grasping.
            shoulder = getattr(self.robot, f"{arm}_arm_joints")[1].global_pose.p
            edge = contact[:3, 0].copy()
            edge[2] = 0.
            edge /= max(np.linalg.norm(edge), 1e-6)
            if edge @ (shoulder - center) < 0:
                edge *= -1
            for shift in (0.025, -0.025, 0.045, -0.045, 0.06, -0.06, 0.075, -0.075):
                for pitch in (0.6, -0.6, 0.9, -0.9, 1.2, -1.2, 0.3, -0.3, 0., 1.5, -1.5):
                    for roll in (0., np.pi):
                        frame = initial @ t3d.euler.euler2mat(roll, pitch, 0)
                        quat = t3d.quaternions.mat2quat(frame)
                        point = center + shift * edge
                        pair = [np.r_[point - d * frame[:, 0], quat] for d in (0.155, 0.12)]
                        raised = np.asarray(self.laptop.get_contact_point(1)[:3]) + shift * edge
                        poses = pair + [np.r_[0.5 * (raised + point) - 0.12 * frame[:, 0], quat]]
                        if all(planner.reachable([self.robot._trans_from_gripper_to_endlink(p, arm) for p in poses])):
                            self._origami_lid_shift = shift * edge
                            return arm, [Action(arm, "move", target_pose=pair[0]),
                                         Action(arm, "move", target_pose=pair[1], constraint_pose=[1, 1, 1, 0, 0, 0]),
                                         Action(arm, "close")]
        raise UnStableError("No reachable approach and lid contact")

    def check_success(self, target=0.4):
        limit = self.laptop.get_qlimits()[0]
        qpos = self.laptop.get_qpos()
        rotate_pose = self.laptop.get_contact_point(1)
        tip_pose = (self.robot.get_left_tcp_pose() if self.arm_tag == "left" else self.robot.get_right_tcp_pose())
        dis = np.sqrt(np.sum((np.array(tip_pose[:3]) - np.array(rotate_pose[:3]))**2))
        return qpos[0] >= limit[0] + (limit[1] - limit[0]) * target and dis < 0.1
