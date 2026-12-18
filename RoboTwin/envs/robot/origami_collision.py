"""Collision geometry shared between the two single-arm Origami planners."""

from copy import copy
from pathlib import Path

import numpy as np
import torch
import yaml


class OrigamiPeer:
    def __init__(self, config_path, side):
        path = Path(config_path).with_name(f"collision_origami_{side}.yml")
        with path.open() as source:
            spheres = yaml.safe_load(source)["collision_spheres"]
        self.local = {
            name: np.array([s["center"] + [s["radius"]] for s in group], dtype=np.float32)
            for name, group in spheres.items() if name != "base_link"
        }

    @staticmethod
    def reserve_clearance(generator):
        # Only the optimization cost gets extra clearance. Keep the full
        # collision envelope and hard margins for trajectory validation.
        rollouts = {id(r): r for r in generator.get_all_rollout_instances()}
        for rollout in rollouts.values():
            cost = getattr(rollout, "robot_self_collision_cost", None)
            if cost is not None:
                config = copy(cost.self_collision_kin_config)
                config.offset = config.offset + 0.0015
                cost.self_collision_kin_config = config

    def bind(self, articulation):
        # A reused planner gets a new SAPIEN articulation on every scene reset.
        self.links = {name: articulation.find_link_by_name(name) for name in self.local}
        self.base = articulation.find_link_by_name("base_link")

    def sync(self, generator):
        inverse = self.base.get_pose().inv()
        groups = []
        for name, local in self.local.items():
            transform = (inverse * self.links[name].get_pose()).to_transformation_matrix()
            group = local.copy()
            group[:, :3] = local[:, :3] @ transform[:3, :3].T + transform[:3, 3]
            groups.append(group)
        model = generator.robot_cfg.kinematics.kinematics_config
        balls = model.link_spheres.new_tensor(np.concatenate(groups))
        if model.get_number_of_spheres("origami_peer") != len(balls):
            raise ValueError("Origami peer sphere count does not match its collision model")
        model.update_link_spheres("origami_peer", balls)


def _moving_spheres(planner, path):
    # Separate FK work buffers preserve both warmed motion-generation graphs.
    from curobo.cuda_robot_model.cuda_robot_model import CudaRobotModel

    config = planner.motion_gen.robot_cfg.kinematics
    model = CudaRobotModel(config)
    q = config.kinematics_config.link_spheres.new_tensor(path)
    indices = config.kinematics_config.link_sphere_idx_map
    ids = config.kinematics_config.link_name_to_idx_map
    moving = (indices != ids["base_link"]) & (indices != ids["origami_peer"])
    return model.get_state(q).get_link_spheres()[:, moving]


def paths_clear(robot, left, right):
    """Check both moving arms at the same indices used by together_move_to_pose."""
    i = j = 0
    timeline = []
    while i < len(left) or j < len(right):
        if i < len(left) and i / len(left) <= j / len(right):
            i += 1
        if j < len(right) and j / len(right) <= i / len(left):
            j += 1
        timeline.append((i - 1, j - 1))

    li, ri = np.asarray(timeline).T
    a = _moving_spheres(robot.left_planner, left)[li]
    b = _moving_spheres(robot.right_planner, right)[ri]
    distances = torch.cdist(a[:, :, :3], b[:, :, :3])
    return bool(torch.all(distances > a[:, :, 3, None] + b[:, None, :, 3] + 0.004))
