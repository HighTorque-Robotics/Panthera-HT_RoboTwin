from ._base_task import Base_Task
from .utils import *
import sapien
import math
from ._GLOBAL_CONFIGS import *
from copy import deepcopy


class grab_roller(Base_Task):

    def setup_demo(self, **kwags):
        super()._init_task_env_(**kwags)

    def load_actors(self):
        ori_qpos = [[0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5], [0, 0, 0.707, 0.707]]
        self.model_id = np.random.choice([0, 2], 1)[0]
        rand_pos = rand_pose(
            xlim=[-0.15, 0.15],
            ylim=[-0.25, -0.05],
            qpos=ori_qpos[self.model_id],
            rotate_rand=True,
            rotate_lim=[0, 0.8, 0],
        )
        self.roller = create_actor(
            scene=self,
            pose=rand_pos,
            modelname="102_roller",
            convex=True,
            model_id=self.model_id,
        )

        self.add_prohibit_area(self.roller, padding=0.1)

    def _origami_grasp(self, arm, end, inward, lift):
        # Both jaws close across the shaft. Tilt the wrists away from each
        # other and screen the entire vertical stroke before closing.
        yaw = np.arctan2(inward[1], inward[0])
        reach = 0.12 - getattr(self.robot, f"{arm}_gripper_bias")
        candidates = []
        for pitch in (1.22, 1.38, 1.05, 1.50, 0.90, 1.75, 1.95, 2.15, 2.35, 2.55):
            for roll in (0., np.pi):
                frame = t3d.euler.euler2mat(roll, pitch, yaw)
                wrist = end - (reach - 0.009) * frame[:, 0]
                quat = t3d.quaternions.mat2quat(frame).tolist()
                candidates.append([(wrist + [0., 0., dz]).tolist() + quat for dz in (0.06, 0., lift)])
        if self.robot_type == "origami-v2":
            # At the far-side rim a small change of azimuth can free the
            # elbow. Retain the handle centre and check both lift endpoints.
            for delta in (0.22, -0.22, 0.42, -0.42, 0.64, -0.64):
                for pitch in (1.22, 1.5, 0.95, 1.85, 2.15, 2.40):
                    for roll in (0., np.pi):
                        frame = t3d.euler.euler2mat(roll, pitch, yaw + delta)
                        wrist = end - (reach - 0.007) * frame[:, 0]
                        quat = t3d.quaternions.mat2quat(frame).tolist()
                        candidates.append([(wrist + [0., 0., dz]).tolist() + quat
                                           for dz in (0.04, 0., lift)])
        chosen = candidates[0]
        if self.need_plan:
            planner = getattr(self.robot, f"{arm}_planner")
            for start in range(0, len(candidates), ROTATE_NUM):
                batch = candidates[start:start + ROTATE_NUM]
                valid = np.ones(len(batch), dtype=bool)
                for poses in zip(*batch):
                    valid &= planner.reachable([self.robot._trans_from_gripper_to_endlink(p, arm) for p in poses])
                if valid.any():
                    chosen = batch[np.argmax(valid)]
                    break
            else:
                raise UnStableError(f"No feasible roller approach and lift for {arm}")
        return arm, [Action(arm, "move", target_pose=chosen[0]),
                     Action(arm, "move", target_pose=chosen[1], constraint_pose=[1, 1, 1, 0, 0, 0]),
                     Action(arm, "close")]

    def _origami_handles(self):
        a, b = sorted([self.roller.get_contact_point(i, "pose").p for i in (0, 1)], key=lambda p: p[0])
        axis = b - a
        axis[2] = 0.
        axis /= np.linalg.norm(axis)
        return a - 0.006 * axis, b + 0.006 * axis, axis

    def play_once(self):
        # Initialize arm tags for left and right arms
        left_arm_tag = ArmTag("left")
        right_arm_tag = ArmTag("right")

        if self.robot_type == "origami-v2":
            a, b, axis = self._origami_handles()
            if min(a[1], b[1]) < -0.225:
                # A handle close to the torso leaves no room to fold the elbow.
                # Use the farther handle to bring the roller into both workspaces.
                arm, handle, inward = ((left_arm_tag, a, axis) if a[1] > b[1] else (right_arm_tag, b, -axis))
                self.move(self._origami_grasp(arm, handle, inward, 0.018))
                self.move(self.move_by_displacement(arm, z=0.018))
                self.move(self.move_by_displacement(arm, y=-0.115 - self.roller.get_pose().p[1]))
                self.move(self.move_by_displacement(arm, z=-0.014))
                self.move(self.open_gripper(arm))
                self.move(self.move_by_displacement(arm, z=0.065))
                if not self.plan_success:
                    return self.info
                self.delay(30)
                a, b, axis = self._origami_handles()
            lift = 0.83 - self.roller.get_pose().p[2]
            self.move(self._origami_grasp(left_arm_tag, a, axis, lift),
                      self._origami_grasp(right_arm_tag, b, -axis, lift))
            self.move(self.move_by_displacement(left_arm_tag, z=lift),
                      self.move_by_displacement(right_arm_tag, z=lift))
        else:
            # Grasp the roller with both arms simultaneously at different contact points
            self.move(
                self.grasp_actor(self.roller, left_arm_tag, pre_grasp_dis=0.08, contact_point_id=0),
                self.grasp_actor(self.roller, right_arm_tag, pre_grasp_dis=0.08, contact_point_id=1),
            )

            # Lift the roller to height 0.85 by moving both arms upward simultaneously
            self.move(
                self.move_by_displacement(left_arm_tag, z=0.85 - self.roller.get_pose().p[2]),
                self.move_by_displacement(right_arm_tag, z=0.85 - self.roller.get_pose().p[2]),
            )

        # Record information about the roller in the info dictionary
        self.info["info"] = {"{A}": f"102_roller/base{self.model_id}"}
        return self.info

    def check_success(self):
        roller_pose = self.roller.get_pose().p
        return (self.is_left_gripper_close() and self.is_right_gripper_close() and roller_pose[2] > 0.8)
