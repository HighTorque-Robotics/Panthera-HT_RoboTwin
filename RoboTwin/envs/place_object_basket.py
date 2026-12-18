from ._base_task import Base_Task
from .utils import *
import sapien
import math


class place_object_basket(Base_Task):

    def setup_demo(self, is_test=False, **kwags):
        super()._init_task_env_(**kwags)

    def load_actors(self):
        self.arm_tag = ArmTag({0: "left", 1: "right"}[np.random.randint(0, 2)])
        self.basket_name = "110_basket"
        self.basket_id = np.random.randint(0, 2)
        toycar_dict = {
            "081_playingcards": [0, 1, 2],
            "057_toycar": [0, 1, 2, 3, 4, 5],
        }
        self.object_name = ["081_playingcards", "057_toycar"][np.random.randint(0, 2)]
        self.object_id = toycar_dict[self.object_name][np.random.randint(0, len(toycar_dict[self.object_name]))]
        if self.arm_tag == "left":  # toycar on left
            self.basket = rand_create_actor(
                scene=self,
                modelname=self.basket_name,
                model_id=self.basket_id,
                xlim=[0.02, 0.02],
                ylim=[-0.08, -0.05],
                qpos=[0.5, 0.5, 0.5, 0.5],
                convex=True,
            )
            self.object = rand_create_actor(
                scene=self,
                modelname=self.object_name,
                model_id=self.object_id,
                xlim=[-0.25, -0.2],
                ylim=[-0.1, 0.1],
                rotate_rand=True,
                rotate_lim=[0, np.pi / 6, 0],
                qpos=[0.707225, 0.706849, -0.0100455, -0.00982061],
                convex=True,
            )
        else:  # toycar on right
            self.basket = rand_create_actor(
                scene=self,
                modelname=self.basket_name,
                model_id=self.basket_id,
                xlim=[-0.02, -0.02],
                ylim=[-0.08, -0.05],
                qpos=[0.5, 0.5, 0.5, 0.5],
                convex=True,
            )
            self.object = rand_create_actor(
                scene=self,
                modelname=self.object_name,
                model_id=self.object_id,
                xlim=[0.2, 0.25],
                ylim=[-0.1, 0.1],
                rotate_rand=True,
                rotate_lim=[0, np.pi / 6, 0],
                qpos=[0.707225, 0.706849, -0.0100455, -0.00982061],
                convex=True,
            )
        self.basket.set_mass(0.5)
        self.object.set_mass(0.01)
        self.object_start_height = self.object.get_pose().p[2]
        self.start_height = self.basket.get_pose().p[2]
        self.add_prohibit_area(self.object, padding=0.1)
        self.add_prohibit_area(self.basket, padding=0.05)

    def play_once(self):
        if self.robot_type == "origami-v2":
            self._origami_load_and_lift()
        else:
            self._place_and_lift()

        self.info["info"] = {
            "{A}": f"{self.object_name}/base{self.object_id}",
            "{B}": f"{self.basket_name}/base{self.basket_id}",
            "{a}": str(self.arm_tag),
            "{b}": str(self.arm_tag.opposite),
        }
        return self.info

    def _origami_deck_grasp(self, arm):
        # A centred pinch can put the wrist beyond its reach. Slide along
        # the long edge, retaining a level closing axis and table clearance.
        contact = self.object.get_contact_point(0, "matrix")
        axis = contact[:3, 0]
        heading = np.arctan2(axis[1], axis[0])
        planner = getattr(self.robot, f"{arm}_planner")
        if self.robot_type == "origami-v2":
            # The contact marker sits on the lower half of the deck. A
            # shallow pitch lets the wrist reach a far, low edge.
            pitches = (0.75, 0.55, 0.4, 0.95, 1.2, 1.45)
            shifts = (-0.026, 0.026)
            # A small yaw adjustment is possible without leaving the long
            # faces. Try the near ends first for the farthest decks.
            headings = [heading + side + delta for delta in (0., -0.24, 0.24) for side in (0., np.pi)]
            for pitch in pitches:
                for yaw in headings:
                    for roll in (0., np.pi):
                        frame = t3d.euler.euler2mat(roll, pitch, yaw)
                        q = t3d.quaternions.mat2quat(frame)
                        for shift in shifts:
                            tip = contact[:3, 3] + shift * axis
                            tip[2] = 0.752 + 0.003 * np.cos(pitch) + self.table_z_bias
                            wrist = tip - 0.14 * frame[:, 0]
                            route = [np.r_[wrist + [0, 0, dz], q] for dz in (0.045, 0., 0.165)]
                            tools = [self.robot._trans_from_gripper_to_endlink(p, arm) for p in route]
                            if all(planner.reachable(tools)):
                                return arm, [Action(arm, "move", target_pose=route[0]),
                                             Action(arm, "move", target_pose=route[1]),
                                             Action(arm, "close", target_gripper_pos=0.53)]
        for pitch in (1.2, 0.95, 0.75, 0.6, 1.45):
            for yaw in (heading, heading + np.pi):
                for roll in (0., np.pi):
                    frame = t3d.euler.euler2mat(roll, pitch, yaw)
                    q = t3d.quaternions.mat2quat(frame)
                    for shift in (-0.018, 0.018):
                        tip = contact[:3, 3] + shift * axis
                        tip[2] = 0.747 + 0.009 * np.cos(pitch) + self.table_z_bias
                        wrist = tip - 0.14 * frame[:, 0]
                        route = [np.r_[wrist + [0, 0, dz], q] for dz in (0.045, 0., 0.165)]
                        tools = [self.robot._trans_from_gripper_to_endlink(p, arm) for p in route]
                        if all(planner.reachable(tools)):
                            return arm, [Action(arm, "move", target_pose=route[0]),
                                         Action(arm, "move", target_pose=route[1]),
                                         Action(arm, "close", target_gripper_pos=0.53)]
        raise UnStableError("No reachable edge grasp for the deck")

    def _origami_load_and_lift(self):
        arm = self.arm_tag
        # Keep the fingertips above the table on the thin deck. The car
        # needs a deeper pinch around the wheel arches.
        cards = self.object_name == "081_playingcards"
        try:
            grasp = self.grasp_actor(self.object, arm, pre_grasp_dis=0.065,
                                     grasp_dis=0.027 if cards else 0.009,
                                     gripper_pos=0.53 if cards else 0.37)
        except UnStableError:
            if not cards:
                raise
            grasp = self._origami_deck_grasp(arm)
        self.move(grasp)
        self.move(self.move_by_displacement(arm, z=0.165))
        if not self.plan_success or self.object.get_pose().p[2] < self.object_start_height + 0.12:
            self.plan_success = False
            return
        # The basket's long axis runs along world Y. Use the far opening
        # so that both wrists can clear the crossbar during release.
        opening = self.basket.get_functional_point(0)
        goal = np.asarray(opening[:3]) + [0., 0., 0.018]
        turns = [0., -0.35, 0.35, -0.7, 0.7, -1.05, 1.05, -1.4, 1.4, np.pi]
        if cards:
            # Present the long edge along the basket and leave space for the
            # open fingers on both sides of the handle.
            wrist = t3d.quaternions.quat2mat(self.get_arm_pose(arm)[3:])
            if self.robot_type == "origami-v2":
                # A shallow wrist approaching from the right can catch the
                # crossbar. Drop the deck through the near opening instead.
                if arm == "right" and wrist[2, 0] > -0.75:
                    goal = np.asarray(self.basket.get_functional_point(1)[:3]) + [0., 0., 0.018]
            align = np.arctan2(wrist[0, 0], wrist[1, 0])
            turns = [align + yaw for yaw in (0., -0.2, 0.2, -0.4, 0.4)] + turns
        self.move(self._origami_upright_place(self.object, arm, goal, turns, approach=0.036))
        self.move(self.move_by_displacement(arm, z=0.06))
        self.move(self.back_to_origin(arm))
        if self.robot_type == "origami-v2":
            # Clear the crossbar with shorter entry and avoid squeezing
            # the thin handle while carrying the loaded basket.
            if not self.plan_success:
                return
            handle = self.grasp_actor(self.basket, arm.opposite, pre_grasp_dis=0.06, gripper_pos=0.16)
            handle[1][1].args.pop("constraint_pose", None)
            self.move(handle)
            self.move(self.move_by_displacement(arm.opposite, x=0.03 if arm == "left" else -0.03, z=0.05))
            return
        self.move(self.grasp_actor(self.basket, arm.opposite, pre_grasp_dis=0.08))
        self.move(self.move_by_displacement(arm.opposite, x=0.03 if arm == "left" else -0.03, z=0.05))

    def _place_and_lift(self):
        # Grasp the toy car
        self.move(self.grasp_actor(self.object, arm_tag=self.arm_tag))

        # Lift the toy car up
        self.move(self.move_by_displacement(arm_tag=self.arm_tag, z=0.15))

        # Get functional points of basket for placing
        f0 = np.array(self.basket.get_functional_point(0))
        f1 = np.array(self.basket.get_functional_point(1))
        place_pose = (f0 if np.linalg.norm(f0[:2] - self.object.get_pose().p[:2])
                      < np.linalg.norm(f1[:2] - self.object.get_pose().p[:2]) else f1)
        place_pose[:2] = f0[:2] if place_pose is f0 else f1[:2]
        place_pose[3:] = (-1, 0, 0, 0) if self.arm_tag == "left" else (0.05, 0, 0, 0.99)

        # Place the toy car in the basket
        self.move(self.place_actor(
            self.object,
            arm_tag=self.arm_tag,
            target_pose=place_pose,
            dis=0.02,
            is_open=False,
        ))

        if not self.plan_success:
            self.plan_success = True  # Try new way
            # Move up and away (recovery motion when plan fails)
            place_pose[0] += -0.15 if self.arm_tag == "left" else 0.15
            place_pose[2] += 0.15
            self.move(self.move_to_pose(arm_tag=self.arm_tag, target_pose=place_pose))

            # Lower down (recovery motion when plan fails)
            place_pose[2] -= 0.05
            self.move(self.move_to_pose(arm_tag=self.arm_tag, target_pose=place_pose))

            # Open gripper to release object
            self.move(self.open_gripper(arm_tag=self.arm_tag))

            # Move arm away and grasp the basket with opposite arm (recovery strategy)
            self.move(
                self.back_to_origin(arm_tag=self.arm_tag),
                self.grasp_actor(self.basket, arm_tag=self.arm_tag.opposite, pre_grasp_dis=0.02),
            )
        else:
            # Open gripper to release object
            self.move(self.open_gripper(arm_tag=self.arm_tag))
            # lift arm up, to avoid collision with the basket
            self.move(self.move_by_displacement(arm_tag=self.arm_tag, z=0.08))
            # Move arm away and grasp the basket with opposite arm
            self.move(
                self.back_to_origin(arm_tag=self.arm_tag),
                self.grasp_actor(self.basket, arm_tag=self.arm_tag.opposite, pre_grasp_dis=0.08),
            )

        # Lift basket a bit after grasping
        self.move(
            self.move_by_displacement(
                arm_tag=self.arm_tag.opposite,
                x=0.05 if self.arm_tag.opposite == "right" else -0.05,
                z=0.05,
            ))

    def check_success(self):
        toy_p = self.object.get_pose().p
        basket_p = self.basket.get_pose().p
        basket_axis = (self.basket.get_pose().to_transformation_matrix()[:3, :3] @ np.array([[0, 1, 0]]).T)
        obj_contact_table = not self.check_actors_contact(self.object_name, "table")
        obj_contact_basket = self.check_actors_contact(self.object_name, self.basket_name)
        return (basket_p[2] - self.start_height > 0.02 and \
                toy_p[2] - self.object_start_height > 0.02 and \
                np.dot(basket_axis.reshape(3), [0, 0, 1]) > 0.5 and \
                np.sum(np.sqrt((toy_p - basket_p)**2)) < 0.15 and \
                obj_contact_table and obj_contact_basket)
