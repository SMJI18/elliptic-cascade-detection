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


class TestUnreleasedOutcomes(unittest.TestCase):
    def test_future_labels_cannot_change_predictions(self):
        import numpy as np
        import torch
        from threadpoolctl import threadpool_limits
        from phase3_adapt import neural, prefix_scaled, rows, update
        from phase3_baselines import candidates
        from protocol import load
        from train_phase2 import net_scores

        graphs, _ = load()
        graphs = prefix_scaled(graphs, STEPS.start - max(DELAYS))
        step, delay, width = STEPS.start, max(DELAYS), min(WINDOWS)
        end = step - delay
        start = end - width + 1
        # Withhold every unreleased outcome, including the labels of the scoring batch.
        hidden = [g if i <= end else dict(g, y=torch.full_like(g["y"], -1))
                  for i, g in enumerate(graphs, start=1)]

        def fit_and_score(data):
            x, y = rows(data, start, end)
            models = candidates(7)
            scores = []
            for family in ("forest", "boosting"):
                estimator = models[family][0].fit(x, y)
                scores.append(estimator.predict_proba(data[step-1]["raw"])[:, 1])
            model, optimizer = neural(7)
            update(model, optimizer, data, start, end, 1)
            scores.extend(net_scores(model, data, [step-1]))
            return scores

        with threadpool_limits(limits=1):
            torch.set_num_threads(1)
            for actual, withheld in zip(fit_and_score(graphs), fit_and_score(hidden)):
                np.testing.assert_allclose(actual, withheld, rtol=0, atol=1e-12)
