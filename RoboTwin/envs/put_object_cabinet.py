from ._base_task import Base_Task
from .utils import *
import sapien
import glob


class put_object_cabinet(Base_Task):

    def setup_demo(self, **kwags):
        super()._init_task_env_(**kwags, table_static=False)

    def load_actors(self):
        self.model_name = "036_cabinet"
        self.model_id = 46653
        self.cabinet = rand_create_sapien_urdf_obj(
            scene=self,
            modelname=self.model_name,
            modelid=self.model_id,
            xlim=[-0.05, 0.05],
            ylim=[0.155, 0.155],
            rotate_rand=False,
            rotate_lim=[0, 0, np.pi / 16],
            qpos=[1, 0, 0, 1],
            fix_root_link=True,
        )
        rand_pos = rand_pose(
            xlim=[-0.25, 0.25],
            ylim=[-0.2, -0.1],
            qpos=[0.707, 0.707, 0.0, 0.0],
            rotate_rand=True,
            rotate_lim=[0, np.pi / 3, 0],
        )
        while abs(rand_pos.p[0]) < 0.2:
            rand_pos = rand_pose(
                xlim=[-0.32, 0.32],
                ylim=[-0.2, -0.1],
                qpos=[0.707, 0.707, 0.0, 0.0],
                rotate_rand=True,
                rotate_lim=[0, np.pi / 3, 0],
            )

        def get_available_model_ids(modelname):
            asset_path = os.path.join("assets/objects", modelname)
            json_files = glob.glob(os.path.join(asset_path, "model_data*.json"))
            available_ids = []
            for file in json_files:
                base = os.path.basename(file)
                try:
                    idx = int(base.replace("model_data", "").replace(".json", ""))
                    available_ids.append(idx)
                except ValueError:
                    continue
            return available_ids

        object_list = [
            "047_mouse",
            "048_stapler",
            "057_toycar",
            "073_rubikscube",
            "075_bread",
            "077_phone",
            "081_playingcards",
            "112_tea-box",
            "113_coffee-box",
            "107_soap",
        ]
        self.selected_modelname = np.random.choice(object_list)
        available_model_ids = get_available_model_ids(self.selected_modelname)
        if not available_model_ids:
            raise ValueError(f"No available model_data.json files found for {self.selected_modelname}")
        self.selected_model_id = np.random.choice(available_model_ids)
        self.object = create_actor(
            scene=self,
            pose=rand_pos,
            modelname=self.selected_modelname,
            convex=True,
            model_id=self.selected_model_id,
        )
        self.object.set_mass(0.01)
        self.add_prohibit_area(self.object, padding=0.01)
        self.add_prohibit_area(self.cabinet, padding=0.01)
        self.prohibited_area.append([-0.15, -0.3, 0.15, 0.3])

    def _open_drawer(self, arm):
        # Keep the fingers above and below the handle. Screen the full pull
        # before closing, including the folded-arm end of the stroke.
        center = np.asarray(self.cabinet.get_contact_point(0)[:3])
        sign = 1 if arm == "left" else -1
        planner = getattr(self.robot, f"{arm}_planner")
        for shift in (-0.055, 0., 0.05):
            for roll in (sign * np.pi / 2, -sign * np.pi / 2):
                for yaw in (0.15, -0.15, 0.32, -0.32, 0.):
                    poses = []
                    for dy in (0., 0.04, 0.08, 0.12):
                        if self.robot_type == "origami-v2":
                            # Leave room for the fingers below the upper drawer.
                            dy *= 1.22
                        for sweep in (0., 0.18, -0.18, 0.36, -0.36, 0.54, -0.54):
                            angle = np.pi / 2 - sign * (yaw + sweep)
                            frame = t3d.euler.euler2mat(roll, 0., angle)
                            grasp = center + [sign * shift, -dy, -0.004] - 0.118 * frame[:, 0]
                            quat = t3d.quaternions.mat2quat(frame)
                            segment = [np.r_[grasp, quat]]
                            if not poses:
                                segment.insert(0, np.r_[grasp - frame[:, 0] * 0.05, quat])
                            if not self.need_plan or all(planner.reachable([
                                    self.robot._trans_from_gripper_to_endlink(p, arm) for p in segment])):
                                poses.extend(segment)
                                break
                        else:
                            break
                    if len(poses) != 5:
                        continue
                    approach = [Action(arm, "move", target_pose=point) for point in poses[:2]]
                    if self.robot_type == "origami-v2":
                        approach[1].args["constraint_pose"] = [1, 1, 1, 0, 0, 0]
                    self.move((arm, approach + [Action(arm, "close")]))
                    for point in poses[2:]:
                        self.move(self.move_to_pose(arm, point.tolist()))
                    if self.plan_success and self.cabinet.get_functional_point(0)[1] > 0.025:
                        raise UnStableError("Drawer did not open far enough")
                    return
        raise UnStableError("No reachable drawer pull")

    def play_once(self):
        arm_tag = ArmTag("right" if self.object.get_pose().p[0] > 0 else "left")
        self.arm_tag = arm_tag
        self.origin_z = self.object.get_pose().p[2]

        if self.robot_type == "origami-v2":
            self.move(self.grasp_actor(self.object, arm_tag, pre_grasp_dis=0.1, gripper_pos=0.09))
            if not self.plan_success:
                return self.info
            self._open_drawer(arm_tag.opposite)
            if not self.plan_success:
                return self.info
            # Clear the drawer lip before crossing it. Fold the wrist inward
            # on the lift when a straight rise would exceed the arm's reach.
            side = -1 if arm_tag == "left" else 1
            start = np.asarray(self.get_arm_pose(arm_tag))
            planner = getattr(self.robot, f"{arm_tag}_planner")
            lifts = [np.r_[start[:3] + [-side * dx, dy, dz], start[3:]]
                     for dz in (0.145, 0.158) for dx, dy in ((0., 0.), (0.045, 0.), (0.075, 0.04), (0., 0.06))]
            if self.need_plan:
                valid = planner.reachable([self.robot._trans_from_gripper_to_endlink(p, arm_tag) for p in lifts])
                if not np.any(valid):
                    raise UnStableError("No reachable lift above drawer lip")
                self.move(self.move_to_pose(arm_tag, lifts[np.argmax(valid)].tolist()))
            else:
                self.move(self.move_to_pose(arm_tag, lifts[0].tolist()))
            if not self.plan_success:
                return self.info
            if self.object.get_pose().p[2] < 0.86:
                raise UnStableError("Object slipped before crossing drawer lip")
            target = np.asarray(self.cabinet.get_functional_point(0)[:3])
            center = target + [side * 0.015, 0.003, 0.098]
            self.move(self._origami_upright_place(
                self.object, arm_tag, center, [0, 0.5, -0.5, 1., -1., 1.5, -1.5, 2., -2., np.pi], approach=0.06,
            ))
        else:
            self.move(self.grasp_actor(self.object, arm_tag=arm_tag, pre_grasp_dis=0.1))
            self.move(self.grasp_actor(self.cabinet, arm_tag=arm_tag.opposite, pre_grasp_dis=0.05))
            for _ in range(4):
                self.move(self.move_by_displacement(arm_tag=arm_tag.opposite, y=-0.04))
            self.move(self.move_by_displacement(arm_tag=arm_tag, z=0.15))
            target_pose = self.cabinet.get_functional_point(0)
            self.move(self.place_actor(
                self.object,
                arm_tag=arm_tag,
                target_pose=target_pose,
                pre_dis=0.13,
                dis=0.1,
            ))

        self.info["info"] = {
            "{A}": f"{self.selected_modelname}/base{self.selected_model_id}",
            "{B}": f"036_cabinet/base{0}",
            "{a}": str(arm_tag),
            "{b}": str(arm_tag.opposite),
        }
        return self.info

    def check_success(self):
        object_pose = self.object.get_pose().p
        target_pose = self.cabinet.get_functional_point(0)
        tag = np.all(abs(object_pose[:2] - target_pose[:2]) < np.array([0.05, 0.05]))
        return ((object_pose[2] - self.origin_z) > 0.007 and (object_pose[2] - self.origin_z) < 0.12 and tag
                and (self.robot.is_left_gripper_open() if self.arm_tag == "left" else self.robot.is_right_gripper_open()))
