import unittest

from phase4_sweep import DELAYS, STEPS, WINDOWS, calendar


class TestPhase4Availability(unittest.TestCase):
    def test_every_prediction_uses_only_released_labels(self):
        actual = {}
        for span, jobs in calendar().items():
            for key in jobs:
                self.assertNotIn(key, actual)
                actual[key] = span
        for step in STEPS:
            for delay in DELAYS:
                end = step - delay
                self.assertEqual(actual["expanding", delay, step], (1, end))
                self.assertEqual(actual["frozen", delay, step], (1, 35 - delay))
                for width in WINDOWS:
                    self.assertEqual(actual[f"recent_{width}", delay, step], (end - width + 1, end))
        self.assertEqual(len(actual), len(STEPS) * len(DELAYS) * (len(WINDOWS) + 2))

    def test_frozen_and_expanding_share_initial_fit(self):
        for delay in DELAYS:
            initial = calendar()[1, 35 - delay]
            self.assertIn(("frozen", delay, 35), initial)
            self.assertIn(("expanding", delay, 35), initial)
