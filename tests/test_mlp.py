"""src/mlp.py의 MLP가 통과해야 하는 테스트. 구현 전에는 전부 실패한다."""
import unittest

import numpy as np
import pandas as pd
import torch

from src.mlp import MLP
from src.mlp_train import mlp_fit_predict


def make(n_in=6, hidden_dim=32, n_layers=2, dropout=0.0):
    torch.manual_seed(0)
    return MLP(n_in, hidden_dim, n_layers, dropout)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


class MLPTest(unittest.TestCase):
    def test_output_has_one_number_per_row(self):
        self.assertEqual(tuple(make()(torch.randn(8, 6)).shape), (8,))

    def test_batch_of_one_keeps_the_batch_axis(self):
        self.assertEqual(tuple(make()(torch.randn(1, 6)).shape), (1,))

    def test_output_depends_on_input(self):
        out = make()(torch.randn(8, 6))
        self.assertGreater(out.std().item(), 0)

    def test_is_not_a_linear_function(self):
        model = make().eval()
        a, b = 10 * torch.randn(16, 6), 10 * torch.randn(16, 6)
        self.assertFalse(torch.allclose(model((a + b) / 2), (model(a) + model(b)) / 2, atol=1e-4))

    def test_size_arguments_change_the_model(self):
        self.assertGreater(n_params(make(n_layers=3)), n_params(make(n_layers=2)))
        self.assertGreater(n_params(make(hidden_dim=64)), n_params(make(hidden_dim=32)))

    def test_dropout_is_active_only_in_training_mode(self):
        model, x = make(dropout=0.5), torch.randn(64, 6)
        model.train()
        self.assertFalse(torch.equal(model(x), model(x)))
        model.eval()
        self.assertTrue(torch.equal(model(x), model(x)))

    def test_gradient_reaches_every_parameter(self):
        model = make()
        self.assertGreater(n_params(model), 0)
        model(torch.randn(64, 6)).sum().backward()
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertGreater(p.grad.abs().sum().item(), 0, name)

    def test_learns_a_nonlinear_target(self):
        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.normal(size=(600, 2)), columns=["a", "b"])
        y = np.abs(X["a"].to_numpy()) - np.abs(X["b"].to_numpy())  # 직선으로는 MAE 약 0.7
        params = {"hidden_dim": 64, "n_layers": 2, "dropout": 0.0,
                  "lr": 3e-3, "weight_decay": 0.0, "batch_size": 64, "epochs": 100}
        pred = mlp_fit_predict(X[:500], y[:500], X[500:], params, seed=0)
        self.assertLess(np.abs(pred - y[500:]).mean(), 0.2)


if __name__ == "__main__":
    unittest.main()
