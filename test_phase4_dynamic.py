"""Wiring checks for the two dynamic baselines, using real Elliptic snapshots."""
import unittest

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from phase4_dynamic import EvolveGCN, prepare, retrieve_state
from protocol import load


class DynamicBaselines(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.graphs = prepare(load()[0][:3])

    def test_classification_gradient_reaches_evolution_through_history(self):
        torch.manual_seed(21)
        model = EvolveGCN(16)
        graphs = list(self.graphs)
        past = graphs[0]["x"].clone().requires_grad_()
        graphs[0] = dict(graphs[0], x=past)
        logits = model(graphs)
        y = graphs[-1]["y"]
        F.binary_cross_entropy_with_logits(logits[y>=0], y[y>=0].float()).backward()
        for layer in model.layers:
            for name, parameter in layer.named_parameters():
                with self.subTest(parameter=name):
                    self.assertIsNotNone(parameter.grad)
                    self.assertGreater(parameter.grad.abs().sum().item(), 0)
        self.assertGreater(past.grad.abs().sum().item(), 0)

    def test_hidden_state_follows_id_after_reordering(self):
        old = self.graphs[0]
        permutation = np.arange(len(old["ids"]))[::-1]
        new = self.graphs[1]["ids"][:1]
        ids = np.r_[old["ids"][permutation], new]
        template = torch.zeros(len(ids), old["x"].shape[1])
        restored = retrieve_state(ids, [(pd.Index(old["ids"]),old["x"])], template)
        torch.testing.assert_close(restored[:-1], old["x"].flip(0))
        self.assertFalse(restored[-1].any())
