"""Run with RoboTwin's Python; no GPU or SAPIEN scene is needed."""

import unittest
from types import SimpleNamespace

import numpy as np
from mplib import Planner
from trajectory import rest_to_rest_path


class TrajectoryTest(unittest.TestCase):
    def assert_bounded_path(self, start, target, limits_v, limits_a):
        position, velocity = rest_to_rest_path(start, target, limits_v, limits_a)
        np.testing.assert_allclose(position[[0, -1]], [start, target], atol=1e-12)
        np.testing.assert_allclose(velocity[[0, -1]], 0, atol=1e-12)
        self.assertTrue(np.all(np.abs(velocity).max(axis=0) <= limits_v + 1e-8))
        self.assertTrue(np.all(np.abs(np.diff(velocity, axis=0) / 0.004).max(axis=0) <= limits_a + 1e-8))
        self.assertTrue(np.all(position >= np.minimum(start, target) - 1e-12))
        self.assertTrue(np.all(position <= np.maximum(start, target) + 1e-12))

    def test_recorded_topp_failure(self):
        # ckpt 3999, seed 100001, action 287: a sub-milliradian joint delta
        # mixed with milliradian deltas makes MPlib's TOPPRA solve fail.
        start = np.array(
            [
                0.2405776607887768,
                2.067214387535383,
                1.5749685983817006,
                -0.2847557409338207,
                0.11123929844386693,
                0.2809048434483373,
            ],
            dtype=np.float32,
        ).astype(float)
        target = np.array(
            [
                0.2405768604701859,
                2.068989213747898,
                1.5745659834909682,
                -0.28535988755480346,
                0.11013157693788833,
                0.2815452388239995,
            ]
        )
        planner = SimpleNamespace(joint_vel_limits=np.ones(6), joint_acc_limits=np.ones(6))
        with self.assertRaisesRegex(RuntimeError, "Fail to parameterize path"):
            Planner.TOPP(planner, np.vstack([start, target]), 1 / 250)
        self.assert_bounded_path(start, target, np.ones(6), np.ones(6))

    def test_stationary(self):
        self.assert_bounded_path(np.ones(6), np.ones(6), np.ones(6), np.ones(6))

    def test_large_mixed_direction_move(self):
        self.assert_bounded_path(
            np.zeros(6),
            np.array([3, -2, 1, 0, 0.1, -0.4]),
            np.array([0.5, 1, 2, 3, 0.2, 1]),
            np.array([1, 0.5, 3, 2, 0.1, 2]),
        )

    def test_invalid_limits(self):
        with self.assertRaises(ValueError):
            rest_to_rest_path(np.zeros(6), np.ones(6), np.zeros(6), np.ones(6))


if __name__ == "__main__":
    unittest.main()
