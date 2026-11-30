"""Bounded joint interpolation for degenerate short TOPP paths."""

import numpy as np


def rest_to_rest_path(start, target, velocity_limits, acceleration_limits, dt=1 / 250):
    """Quintic interpolation with zero endpoint velocity and acceleration.

    This is time parameterization of an existing straight joint path, not
    collision planning. Duration respects the supplied per-joint limits.
    """
    start, target = np.asarray(start, dtype=float), np.asarray(target, dtype=float)
    velocity_limits = np.asarray(velocity_limits, dtype=float)
    acceleration_limits = np.asarray(acceleration_limits, dtype=float)
    if not (start.shape == target.shape == velocity_limits.shape == acceleration_limits.shape):
        raise ValueError("Joint positions and limits must have identical shapes")
    if not all(np.isfinite(x).all() for x in (start, target, velocity_limits, acceleration_limits)):
        raise ValueError("Joint positions and limits must be finite")
    if dt <= 0 or not np.isfinite(dt) or np.any(velocity_limits <= 0) or np.any(acceleration_limits <= 0):
        raise ValueError("Timestep, velocity limits and acceleration limits must be positive")
    delta = target - start
    # max(s') = 15/8, max(abs(s'')) = 10/sqrt(3), for s(u)=10u^3-15u^4+6u^5.
    duration = max(
        15 * dt,
        np.max(1.875 * np.abs(delta) / velocity_limits),
        np.sqrt(np.max((10 / np.sqrt(3)) * np.abs(delta) / acceleration_limits)),
    )
    intervals = int(np.ceil(duration / dt))
    duration = intervals * dt
    u = np.arange(intervals + 1, dtype=float)[:, None] / intervals
    position = start + (10 * u**3 - 15 * u**4 + 6 * u**5) * delta
    velocity = (30 * u**2 - 60 * u**3 + 30 * u**4) * delta / duration
    return position, velocity
