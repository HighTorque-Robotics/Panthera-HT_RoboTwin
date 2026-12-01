from ._base_task import Base_Task
from ._recorded_home import RecordedHomeMixin
from .utils import *
import sapien
import math
from ._GLOBAL_CONFIGS import *
from copy import copy
from types import SimpleNamespace


class move_pillbottle_pad_topdown(RecordedHomeMixin, Base_Task):

    def setup_demo(self, **kwags):
        self.single_arm_mode = kwags.get("arm_mode") == "single"
        self.panthera_mode = bool(kwags.get("panthera_mode", False))
        self.panthera_place_pre_dis = float(kwags.get("panthera_place_pre_dis", 0.05))
        self.panthera_pad_y_lim = kwags.get("panthera_pad_y_lim", [-0.2, 0.1])
        self.bottle_y_lim = kwags.get("panthera_bottle_y_lim", [-0.1, 0.1]) if self.panthera_mode else [-0.1, 0.1]
        super()._init_task_env_(**kwags)
        # A single physical arm executes every action through the left API;
        # grasp_actor keeps the logical grasp direction separate and evaluates
        # both direction hypotheses before creating those actions.
        self.execution_arm_side = (
            "left"
            if self.single_arm_mode
            else ("right" if self.pillbottle.get_pose().p[0] > 0 else "left")
        )
        # Physics validation still consumes the historical field name.
        self.active_arm_side = self.execution_arm_side

    def load_actors(self):
        rand_pos = rand_pose(
            xlim=[-0.25, 0.25],
            ylim=self.bottle_y_lim,
            qpos=[0.5, 0.5, 0.5, 0.5],
            rotate_rand=False,
        )
        while abs(rand_pos.p[0]) < 0.05:
            rand_pos = rand_pose(
                xlim=[-0.25, 0.25],
                ylim=self.bottle_y_lim,
                qpos=[0.5, 0.5, 0.5, 0.5],
                rotate_rand=False,
            )

        self.pillbottle_id = np.random.choice([1, 2, 3, 4, 5], 1)[0]
        self.pillbottle = create_actor(
            scene=self,
            pose=rand_pos,
            modelname="080_pillbottle",
            convex=True,
            model_id=self.pillbottle_id,
        )
        self.pillbottle.set_mass(0.05)

        if rand_pos.p[0] > 0:
            xlim = [0.05, 0.25]
        else:
            xlim = [-0.25, -0.05]
        target_rand_pose = rand_pose(
            xlim=xlim,
            ylim=self.panthera_pad_y_lim if self.panthera_mode else [-0.2, 0.1],
            qpos=[1, 0, 0, 0],
            rotate_rand=False,
        )
        while (np.sqrt((target_rand_pose.p[0] - rand_pos.p[0])**2 + (target_rand_pose.p[1] - rand_pos.p[1])**2) < 0.1):
            target_rand_pose = rand_pose(
                xlim=xlim,
                ylim=self.panthera_pad_y_lim if self.panthera_mode else [-0.2, 0.1],
                qpos=[1, 0, 0, 0],
                rotate_rand=False,
            )
        half_size = [0.04, 0.04, 0.0005]
        self.pad = create_box(
            scene=self,
            pose=target_rand_pose,
            half_size=half_size,
            color=(0, 0, 1),
            name="box",
            is_static=True,
        )
        self.add_prohibit_area(self.pillbottle, padding=0.05)
        self.add_prohibit_area(self.pad, padding=0.1)

    # CuRobo goal-frame weights: hold rotation and tool Y/Z; travel along tool X.
    _vertical_constraint = [1, 1, 1, 0, 1, 1]

    def choose_grasp_pose(self, actor, arm_tag, pre_dis=0.1, target_dis=0, contact_point_id=None):
        if not self.panthera_mode:
            return super().choose_grasp_pose(actor, arm_tag, pre_dis, target_dis, contact_point_id)
        if not self.plan_success:
            return None, None

        plan = self.robot.left_plan_path if arm_tag == "left" else self.robot.right_plan_path
        ids = contact_point_id if isinstance(contact_point_id, list) else [contact_point_id]
        # The cap and pad impose no yaw alignment: preserve the chosen jaw yaw
        # throughout transport. Predict pad poses assuming a rigid grasp, then
        # use the actual bottle pose after lifting to correct for settling.
        down = np.array([0., 0., -1.])
        # Prefer the existing clearance. Near the reach boundary a shorter
        # vertical lead-in / lift can still clear the cap and the flat pad.
        for clearance, lift_height in ((pre_dis, 0.05), (0.035, 0.035), (0.02, 0.035)):
            seen = set()
            for offset in (0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180):
                for i, frame in actor.iter_contact_points("matrix"):
                    if (contact_point_id is not None and i not in ids) or frame[2, 1] < 0.95:
                        continue
                    jaw = -frame[:3, 2].copy()
                    jaw[2] = 0.
                    if np.linalg.norm(jaw) < 1e-8:
                        continue
                    jaw = t3d.axangles.axangle2mat([0, 0, 1], np.deg2rad(offset)) @ (jaw / np.linalg.norm(jaw))
                    key = tuple(np.r_[frame[:3, 3], jaw].round(5))
                    if key in seen:
                        continue
                    seen.add(key)
                    quat = t3d.quaternions.mat2quat(np.column_stack((down, jaw, np.cross(down, jaw))))
                    pre = np.r_[frame[:3, 3] - down * (0.12 + clearance), quat]
                    grasp = np.r_[frame[:3, 3] - down * (0.12 + target_dis), quat]
                    lift = grasp.copy(); lift[2] += lift_height
                    grasp_paths = []
                    last = None
                    for pose, constraint in ((pre, None), (grasp, self._vertical_constraint), (lift, None)):
                        path = plan(pose.tolist(), constraint_pose=constraint, last_qpos=last)
                        if path['status'] != 'Success':
                            break
                        grasp_paths.append(path)
                        last = path['position'][-1]
                    else:
                        # Relative bottle-to-wrist geometry is translation invariant.
                        # Evaluate the original aligned placement at the hypothetical
                        # grasp, without moving the simulated robot or bottle.
                        preview = copy(self)
                        preview.robot = SimpleNamespace(get_left_ee_pose=lambda: grasp,
                                                        get_right_ee_pose=lambda: grasp)
                        pad = self.pad.get_functional_point(1)
                        aligned = [preview.get_place_pose(actor, arm_tag, pad, functional_point_id=0,
                                                          pre_dis=d, pre_dis_axis='fp')
                                   for d in (self.panthera_place_pre_dis, 0)]
                        for mode, targets, constraint in (
                            ('vertical', self._vertical_place_targets(grasp, actor), self._vertical_constraint),
                            ('aligned', aligned, None),
                        ):
                            before = plan(list(targets[0]), last_qpos=last)
                            if before['status'] != 'Success':
                                continue
                            if plan(list(targets[1]), constraint_pose=constraint,
                                    last_qpos=before['position'][-1])['status'] == 'Success':
                                self._grasp_paths = grasp_paths
                                self._clearance = clearance
                                self._lift_height = lift_height
                                self._place_mode = mode
                                self._topdown_yaw = offset
                                return pre.tolist(), grasp.tolist()
        return None, None

    def _vertical_place_targets(self, wrist, actor):
        place = np.array(wrist, dtype=float)
        place[:3] += np.asarray(self.pad.get_functional_point(1)[:3]) - actor.get_functional_point(0, 'pose').p
        preplace = place.copy()
        preplace[2] += self.panthera_place_pre_dis
        return preplace, place

    def _execute_segment(self, arm_tag, segment):
        getattr(self, str(arm_tag) + "_joint_path").append(segment)
        control = dict(left_arm=None, right_arm=None, left_gripper=None, right_gripper=None)
        control[str(arm_tag) + "_arm"] = segment
        self.take_dense_action(control)

    def play_once(self):
        execution_arm_tag = ArmTag(self.execution_arm_side)

        if not self.need_plan and self.panthera_mode:
            paths = getattr(self, str(execution_arm_tag) + "_joint_path")
            choice = paths[0].get("topdown_selection", {})
            self._place_mode = choice.get("place_mode", "aligned")
            self._topdown_yaw = choice.get("yaw_offset_deg", 0)
            self._clearance = choice.get("pre_grasp_m", 0.06)
            self._lift_height = choice.get("lift_m", 0.05)

        z_before = float(self.pillbottle.get_pose().p[2])
        # Grasp the pillbottle
        arm, actions = self.grasp_actor(
            self.pillbottle,
            arm_tag=execution_arm_tag,
            pre_grasp_dis=0.06,
            gripper_pos=0,
        )
        # Only the final approach (second move) needs the vertical constraint.
        if self.panthera_mode and len(actions) > 1 and actions[1].action == "move":
            actions[1].args["constraint_pose"] = self._vertical_constraint
        if self.need_plan and self.panthera_mode:
            # Use the very paths checked in choose_grasp_pose; replanning the
            # same goals can select a different IK branch or fail at the edge.
            pre, pinch, lift = self._grasp_paths
            self._execute_segment(arm, pre)
            self._execute_segment(arm, pinch)
            self.move((arm, [actions[-1]]))
            self._execute_segment(arm, lift)
        else:
            self.move((arm, actions))
            self.move(self.move_by_displacement(arm_tag=execution_arm_tag, z=0.05))

        if self.panthera_mode and self.pillbottle.get_pose().p[2] - z_before < 0.03:
            raise UnStableError("Bottle did not physically lift 3 cm")

        logical_arm_tag = getattr(self, "_selected_grasp_arm", execution_arm_tag) if self.single_arm_mode else execution_arm_tag

        # Get the target pose for placing the pillbottle
        target_pose = self.pad.get_functional_point(1)
        place_pre_dis = self.panthera_place_pre_dis if self.panthera_mode else 0.05

        if self.panthera_mode:
            if self.need_plan and self.plan_success:
                # Physics changes the wrist-to-cap offset slightly. Recheck both
                # placement choices from the measured grasp before committing.
                plan = self.robot.left_plan_path if execution_arm_tag == "left" else self.robot.right_plan_path
                modes = [self._place_mode, 'aligned' if self._place_mode == 'vertical' else 'vertical']
                for mode in modes:
                    if mode == 'vertical':
                        preplace, place = self._vertical_place_targets(self.get_arm_pose(execution_arm_tag), self.pillbottle)
                        constraint = self._vertical_constraint
                    else:
                        preplace, place = [self.get_place_pose(self.pillbottle, logical_arm_tag, target_pose,
                                              functional_point_id=0, pre_dis=d, pre_dis_axis='fp',
                                              execution_arm_tag=execution_arm_tag) for d in (place_pre_dis, 0)]
                        constraint = None
                    pre_path = plan(list(preplace))
                    if pre_path['status'] != 'Success':
                        continue
                    final_path = plan(list(place), constraint_pose=constraint, last_qpos=pre_path['position'][-1])
                    if final_path['status'] == 'Success':
                        break
                else:
                    raise UnStableError("No feasible pad approach and descent with measured bottle pose")
                self._place_mode = mode
                for segment in (pre_path, final_path):
                    self._execute_segment(execution_arm_tag, segment)
                self.move(self.open_gripper(execution_arm_tag))
            elif not self.need_plan:
                # move consumes the two accepted native paths in their original order.
                self.move((execution_arm_tag, [Action(execution_arm_tag, 'move', target_pose=[0]*7),
                                              Action(execution_arm_tag, 'move', target_pose=[0]*7),
                                              Action(execution_arm_tag, 'open', target_gripper_pos=1.)]))
        else:
            self.move(self.place_actor(self.pillbottle, arm_tag=logical_arm_tag,
                                       execution_arm_tag=execution_arm_tag, target_pose=target_pose,
                                       pre_dis=place_pre_dis, dis=0, functional_point_id=0, pre_dis_axis='fp'))

        if self.panthera_mode and self.plan_success:
            choice = dict(place_mode=self._place_mode, yaw_offset_deg=self._topdown_yaw,
                          pre_grasp_m=self._clearance, lift_m=self._lift_height)
            if self.need_plan:
                getattr(self, str(execution_arm_tag) + "_joint_path")[0]["topdown_selection"] = choice
            self.info["topdown_selection"] = choice
            self._return_home(execution_arm_tag)
            if not self._at_home():
                raise UnStableError("Topdown pillbottle did not return to home")
        self.info["info"] = {
            "{A}": f"080_pillbottle/base{self.pillbottle_id}",
            "{a}": "robot" if self.single_arm_mode else str(execution_arm_tag),
        }

        return self.info

    def check_success(self):
        pillbottle_pos = self.pillbottle.get_pose().p
        target_pos = self.pad.get_pose().p
        eps1 = 0.03
        gripper_open = self.robot.is_left_gripper_open()
        if not self.single_arm_mode:
            gripper_open = gripper_open and self.robot.is_right_gripper_open()
        return (np.all(abs(pillbottle_pos[:2] - target_pos[:2]) < np.array([eps1, eps1]))
                and np.abs(self.pillbottle.get_pose().p[2] - (0.741 + self.table_z_bias)) < 0.005
                and gripper_open)
