import unittest

import numpy as np

from astroscout.sungrazer import peaks, tracks
from astroscout.sungrazer_stack import StackConfig, shift_and_stack


class StackTests(unittest.TestCase):
    def test_recovers_below_single_frame_threshold_with_missing_frame(self):
        rng = np.random.default_rng(1203)
        times = np.array([0, .18, .42, .64, .81, 1.04, 1.21, 1.41, 1.65, 1.83])
        y, x = np.mgrid[:96, :96]
        center = np.array([42.3, 48.7])
        velocity = np.array([8.0, -6.0])
        at = center + (times[:, None] - np.median(times)) * velocity
        cube = rng.normal(size=(len(times), *x.shape)).astype(np.float32)
        for frame, (cx, cy) in zip(cube, at):
            frame += 3.6 * np.exp(-((x-cx)**2 + (y-cy)**2) / (2 * .95**2))
        cube[4] = np.nan
        cube[2, 24, 21] = 180.
        baseline = tracks(peaks(cube), times)
        self.assertFalse(any(np.linalg.norm(np.array(t["velocity_px_hour"]) - velocity) < 2 for t in baseline))
        result = shift_and_stack(
            cube, times, StackConfig(max_speed=12, velocity_step=2, threshold=6.0)
        )
        matched = [h for h in result["hypotheses"]
                   if np.linalg.norm(np.array(h["reference_xy"]) - center) < 1.5
                   and np.linalg.norm(np.array(h["velocity_px_hour"]) - velocity) < 1.5]
        self.assertTrue(matched, result)
        self.assertNotIn(4, matched[0]["frame_indices"])
        self.assertFalse(result["report_allowed"])

    def test_single_frame_artifact_and_stationary_source_do_not_pass(self):
        times = np.linspace(0, 1.6, 9)
        rng = np.random.default_rng(12)
        y, x = np.mgrid[:64, :64]
        cube = rng.normal(size=(len(times), *x.shape)).astype(np.float32)
        cube += 30 * np.exp(-((x-42)**2 + (y-42)**2)/2)
        cube[4, 30, 30] = 1000
        result = shift_and_stack(cube, times, StackConfig(max_speed=10, velocity_step=2))
        self.assertEqual(result["hypotheses"], [])

    def test_strict_time_validation_and_search_budget(self):
        cube = np.ones((5, 64, 64), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "strictly"):
            shift_and_stack(cube, np.ones(5), StackConfig())
        with self.assertRaisesRegex(ValueError, "budget"):
            shift_and_stack(cube, np.arange(5), StackConfig(max_speed=100, velocity_step=.1))


if __name__ == "__main__":
    unittest.main()
