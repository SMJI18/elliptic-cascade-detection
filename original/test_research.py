"""Small regression tests for graph direction, timing and unknown-label accounting."""
import unittest

import numpy as np
import pandas as pd

from research import feature_sets
from review_policy import summarize_queue


class ResearchChecks(unittest.TestCase):
    def test_future_and_outgoing_nodes_cannot_change_past_features(self):
        local = pd.DataFrame({"amount": [1., 3., 8., 100.]}, index=[10, 20, 30, 40])
        step = np.array([1, 1, 1, 2])
        edges = pd.DataFrame({"txId1": [10, 20, 40, 30], "txId2": [20, 30, 30, 40]})
        first = dict(feature_sets(local, edges, step))
        local.loc[40] = 9999
        second = dict(feature_sets(local, edges, step))
        np.testing.assert_array_equal(first["two_hop"][:3], second["two_hop"][:3])
        np.testing.assert_array_equal(first["two_hop"][2], [8, 1, 3, 0, 1, 1])

    def test_unknown_label_precision_bounds(self):
        queue = pd.DataFrame({"label": ["1", "unknown", "unknown", "2"]})
        summary = summarize_queue(queue, known_illicit=3, budget=0.01)
        self.assertEqual(summary["selected"], 4)
        self.assertEqual(summary["precision_lower"], 0.25)
        self.assertEqual(summary["precision_upper"], 0.75)


if __name__ == "__main__":
    unittest.main()
