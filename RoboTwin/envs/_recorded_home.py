"""Shared recorded joint-space homing for fruit demonstrations."""

import numpy as np
from .utils.create_actor import UnStableError


class RecordedHomeMixin:
    home_atol = 0.01

    def _return_home(self, arm_tag):
        # Store this joint-space segment alongside the Cartesian planner paths.
        # Returning by end-effector pose alone does not guarantee joint zeros.
        side = str(arm_tag)
        home = np.asarray(getattr(self.robot, side + "_homestate"), dtype=float)
        paths = getattr(self, side + "_joint_path")
        if self.need_plan:
            start = np.asarray(getattr(self.robot, f"get_{side}_arm_jointState")()[:-1])
            delta = home - start
            dt = self.scene.get_timestep()
            # Quintic interpolation with zero endpoint velocity and <= 1 rad/s peak.
            steps = max(2, int(np.ceil(max(1.0, 1.875 * np.max(abs(delta))) / dt)))
            u = np.linspace(0., 1., steps + 1)[:, None]
            q = start + (10*u**3 - 15*u**4 + 6*u**5) * delta
            dq = (30*u**2 * (1-u)**2) * delta / (steps*dt)
            q[-1] = home
            # Hold the target for 0.4 s so the simulated arm can settle.
            hold = int(np.ceil(0.4 / dt))
            segment = {"status": "Success", "phase": "home",
                       "position": np.vstack((q, np.tile(home, (hold, 1)))),
                       "velocity": np.vstack((dq, np.zeros((hold, len(home)))))}
            paths.append(segment)
        else:
            idx = getattr(self, side + "_cnt")
            if idx >= len(paths) or paths[idx].get("phase") != "home":
                raise UnStableError("Missing recorded return-home trajectory")
            segment = paths[idx]
            setattr(self, side + "_cnt", idx + 1)
        control = dict(left_arm=None, right_arm=None, left_gripper=None, right_gripper=None)
        control[side + "_arm"] = segment
        self.take_dense_action(control)

    def _at_home(self, atol=None):
        tol = self.home_atol if atol is None else atol
        sides = ("left",) if self.single_arm_mode else ("left", "right")
        for side in sides:
            home = np.asarray(getattr(self.robot, side + "_homestate"))
            actual = getattr(self.robot, f"get_{side}_arm_real_jointState")()[:-1]
            if not np.allclose(actual, home, atol=tol, rtol=0):
                return False
        return True
