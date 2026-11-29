"""Phase 2 real-data wiring and HTTP parity regression tests."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from fastapi.testclient import TestClient

from model import MCNGODE, history_for
from protocol import load
from service import app, artifacts


class Wiring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graphs, cls.stats = load()
        torch.manual_seed(42)
        cls.model = MCNGODE().eval()
        cls.g = cls.graphs[3]
        cls.args = (cls.g["x"][:100], cls.g["edge"][:,(cls.g["edge"]<100).all(0)],
                    cls.g["macro"], history_for(cls.graphs,3))

    def test_gradients(self):
        net = self.model
        logits,_ = net(*self.args)
        logits.mean().backward()
        for param in [net.hawkes.excitation, net.hawkes.decay,net.macro_encoder[0].weight,
                      net.drift[0].weight, net.attention.weight]:
            self.assertGreater(param.grad.abs().max().item(),0)
        with torch.no_grad():
            net.hawkes.excitation.add_(1)
            self.assertFalse(torch.allclose(logits,net(*self.args)[0]))
            net.hawkes.excitation.sub_(1)
            changed = (*self.args[:2],self.args[2]+1,self.args[3])
            self.assertFalse(torch.allclose(logits,net(*changed)[0]))

    def test_api(self):
        directory = os.environ.get("MCNGODE_RESULTS")
        with tempfile.TemporaryDirectory() as tmp:
            if directory:
                net = MCNGODE().eval()
                net.load_state_dict(torch.load(Path(directory)/"model_42.pt",weights_only=True))
            else:
                net = self.model
                torch.save(net.state_dict(),Path(tmp)/"model_42.pt")
                np.savez(Path(tmp)/"scaler.npz",**self.stats)
            with patch.dict(os.environ,MCNGODE_RESULTS=directory or tmp), TestClient(app) as client:
                artifacts.cache_clear()
                batch=dict(features=self.g["raw"][:100].tolist(),edges=self.args[1].T.tolist(),
                           previous_snapshot_summary=self.g["context"].tolist(),
                           previous_volumes=self.args[3].tolist())
                result=client.post("/score",json=batch)
                result.raise_for_status()
                with torch.no_grad():
                    expected=net(*self.args)[0].sigmoid().numpy()
                np.testing.assert_allclose(result.json()["scores"],expected,atol=1e-5,rtol=0)


if __name__ == "__main__":
    unittest.main()
