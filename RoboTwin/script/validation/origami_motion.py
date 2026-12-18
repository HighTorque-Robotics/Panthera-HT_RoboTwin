"""Conservative simulation screening for Origami seed selection and replay."""

from collections import Counter
from pathlib import Path
from xml.etree import ElementTree

import numpy as np


class OrigamiMotion:
    """Observe actual motion, including contacts outside planned paths.

    The displacement, impulse, penetration and object speed thresholds are
    review thresholds for this simulation, not certified hardware ratings.
    """

    def __init__(self, task, task_monitor=None):
        self.task_monitor = task_monitor
        self.dt = task.scene.get_timestep()
        self.robot = task.robot.left_entity
        urdf = Path(__file__).resolve().parents[2] / "assets/embodiments/origami-v2/origami_v2.urdf"
        limits = {j.get("name"): float(j.find("limit").get("velocity"))
                  for j in ElementTree.parse(urdf).findall("joint") if j.get("type") == "revolute"}
        joints = self.robot.get_active_joints()
        self.ids = [i for i, joint in enumerate(joints) if joint.name in limits]
        if len(self.ids) != 14:
            raise ValueError("Expected both seven-axis Origami arms")
        self.velocity = np.array([limits[joints[i].name] for i in self.ids])
        self.table = task.table.name
        self.links = {link.name for link in self.robot.get_links()}
        self.objects = [
            e for e in task.scene.get_entities() if e.name not in self.links
            and any(type(c).__name__ == "PhysxRigidDynamicComponent" for c in e.components)
        ]
        self.frames = [self.robot.get_qpos()]
        self.xyz = [[e.pose.p for e in self.objects]]
        self.contacts = Counter()
        self.max_impulse = self.depth = 0.0
        self.pair = ""

    def on_physics_step(self, task):
        self.frames.append(self.robot.get_qpos())
        if self.objects:
            self.xyz.append([e.pose.p for e in self.objects])
        for contact in task.scene.get_contacts():
            a, b = (body.entity.name for body in contact.bodies)
            if a not in self.links:
                if b not in self.links:
                    continue
                a, b = b, a
            for point in contact.points:
                impulse = float(np.linalg.norm(point.impulse))
                self.depth = max(self.depth, -float(point.separation))
                if impulse < 1e-6:
                    continue
                if b == self.table:
                    self.contacts[a] += 1
                if b in self.links:
                    self.contacts[f"self:{a}+{b}"] += 1
                if impulse > self.max_impulse:
                    self.max_impulse = impulse
                    self.pair = f"{a}+{b}"

    def result(self):
        joints = np.asarray(self.frames)[:, self.ids]
        delta = np.abs(np.diff(joints, axis=0))
        step = float(delta.max(initial=0))
        ratio = float((delta / self.dt / self.velocity).max(initial=0))
        speed, name = 0.0, ""
        if len(self.xyz) > 1:
            speeds = np.linalg.norm(np.diff(self.xyz, axis=0), axis=2) / self.dt
            speed = float(speeds.max())
            name = self.objects[speeds.max(axis=0).argmax()].name
        flags = []
        if not len(delta) or not np.isfinite([step, ratio, speed, self.depth, self.max_impulse]).all():
            flags.append("invalid_motion")
        if any(k.startswith("self:") for k in self.contacts):
            flags.append("self_contact")
        if any(not k.startswith("self:") for k in self.contacts):
            flags.append("table_contact")
        if ratio > 1 or step > 0.025:
            flags.append("joint_motion")
        if self.depth > 0.003:
            flags.append("penetration")
        if self.max_impulse > 1.0:
            flags.append("impulse")
        if speed > 1.5:
            flags.append("object_speed")
        return dict(steps=len(delta), dt=self.dt, contacts=dict(self.contacts), joint_step_rad=step,
                    velocity_ratio=ratio, max_impulse_Ns=self.max_impulse, pair=self.pair,
                    penetration_mm=self.depth * 1000, object_m_s=speed, fast_object=name, flags=flags)

    def finalize(self, task):
        report = self.task_monitor.finalize(task) if self.task_monitor is not None else {}
        audit = self.result()
        report["origami_motion"] = audit
        task_ok = report.pop("diagnostic_only", False) or report.get("physical_validation_passed", True)
        report["physical_validation_passed"] = bool(task_ok and not audit["flags"])
        return report
