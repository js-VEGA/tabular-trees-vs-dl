"""재현 확장의 신경망 학습 규칙 테스트 (결정 0002의 "신경망 학습 규칙")."""
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from src.nn_train import accuracy, fit

SCHEDULER = {"patience": 2, "factor": 0.2, "min_lr": 2e-5}
PARAMS = {"lr": 0.05, "weight_decay": 0.0, "batch_size": 64, "lr_scheduler": False}


class Linear(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.layer = nn.Linear(n, 1)

    def forward(self, x):
        return self.layer(x).squeeze(-1)


class ConstantInTraining(nn.Module):
    """학습 모드의 loss는 그대로, 평가 모드의 loss는 부를 때마다 좋아지는 모델."""

    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(()))
        self.calls = 0

    def forward(self, x):
        if self.training:
            return x[:, 0] * 0 * self.w
        self.calls += 1
        return x[:, 0] * self.calls * 0.01


def data(n=256, flip=0.0):
    torch.manual_seed(0)
    x = torch.randn(n, 3)
    y = (x[:, 0] > 0).float()
    noisy = torch.rand(n) < flip
    return x, torch.where(noisy, 1 - y, y)


def run(model, params=None, max_epochs=20, patience=5, x=None, y=None, xv=None, yv=None):
    if x is None:
        x, y = data()
    if xv is None:
        xv, yv = x, y
    return fit(model, x, y, xv, yv, {**PARAMS, **(params or {})}, max_epochs, patience, SCHEDULER)


class FitTest(unittest.TestCase):
    def test_learns_a_separable_target(self):
        x, y = data()
        torch.manual_seed(0)
        model = Linear(3)
        run(model, x=x, y=y)
        self.assertGreater(accuracy(model, x, y), 0.95)

    def test_stops_after_patience_epochs_without_improvement(self):
        out = run(Linear(3), {"lr": 0.0}, max_epochs=20, patience=5)
        self.assertEqual((out["best_epoch"], out["stopped_epoch"]), (1, 6))

    def test_reports_the_last_epoch_when_the_limit_is_reached(self):
        out = run(ConstantInTraining(), max_epochs=7, patience=5)
        self.assertEqual((out["best_epoch"], out["stopped_epoch"]), (7, 7))

    def test_restores_the_weights_of_the_best_epoch(self):
        # 라벨이 다른 validation이라 학습할수록 나빠진다. 마지막 가중치가 남으면 실패한다
        x, y = data()
        torch.manual_seed(0)
        model = Linear(3)
        out = run(model, x=x, y=y, xv=x, yv=1 - y, patience=5)
        self.assertLess(out["best_epoch"], out["stopped_epoch"])
        model.eval()
        with torch.no_grad():
            restored = F.binary_cross_entropy_with_logits(model(x), 1 - y).item()
        self.assertAlmostEqual(restored, out["val_loss"], places=6)

    def test_scheduler_lowers_lr_when_train_loss_stalls_even_if_validation_improves(self):
        out = run(ConstantInTraining(), {"lr_scheduler": True, "lr": 1e-3}, max_epochs=5, patience=5)
        self.assertAlmostEqual(out["final_lr"], 2e-4)

    def test_scheduler_is_off_unless_asked(self):
        out = run(ConstantInTraining(), {"lr": 1e-3}, max_epochs=5, patience=5)
        self.assertEqual(out["final_lr"], 1e-3)

    def test_scheduler_never_raises_an_lr_below_the_minimum(self):
        out = run(ConstantInTraining(), {"lr_scheduler": True, "lr": 1e-5}, max_epochs=8, patience=8)
        self.assertEqual(out["final_lr"], 1e-5)

    def test_diverged_training_has_no_best_epoch(self):
        class Nan(Linear):
            def forward(self, x):
                return super().forward(x) * float("nan")

        out = run(Nan(3), max_epochs=20, patience=3)
        self.assertEqual((out["best_epoch"], out["stopped_epoch"]), (0, 3))

    def test_accuracy_is_the_exact_fraction_so_ties_with_sklearn_stay_ties(self):
        x = torch.cat([torch.ones(713, 1), -torch.ones(287, 1)])

        class First(nn.Module):
            def forward(self, x):
                return x[:, 0]

        self.assertEqual(accuracy(First(), x, torch.ones(1000)), 0.713)

    def test_wrong_output_shape_is_rejected(self):
        with self.assertRaises(ValueError):
            run(nn.Linear(3, 1))

    def test_one_time_is_kept_per_epoch(self):
        out = run(Linear(3), max_epochs=4, patience=9)
        self.assertEqual(len(out["epoch_seconds"]), out["stopped_epoch"])


if __name__ == "__main__":
    unittest.main()
