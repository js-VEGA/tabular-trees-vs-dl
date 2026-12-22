"""학습 루프와 전처리 테스트. MLP 구현과 무관하게 통과해야 한다 (선형 대역 모델 사용)."""
import unittest

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.mlp_train import mlp_fit_predict, preprocess

PARAMS = {"hidden_dim": 1, "n_layers": 1, "dropout": 0.0,
          "lr": 0.05, "weight_decay": 0.0, "batch_size": 32, "epochs": 100}


class Linear(nn.Module):
    def __init__(self, n_in, hidden_dim, n_layers, dropout):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(n_in))
        self.b = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        return x @ self.w + self.b


def frame(x, gap, cat):
    return pd.DataFrame({"x": x, "gap": gap,
                         "cat": pd.Categorical(cat, categories=["a", "b", "c"])})


class PreprocessTest(unittest.TestCase):
    def test_statistics_come_from_training_rows_only(self):
        train = frame(np.arange(10.0), np.arange(10.0), ["a", "b"] * 5)
        near = frame([1.0], [1.0], ["a"])
        far = frame([1e9], [1e9], ["c"])
        np.testing.assert_array_equal(preprocess(train, near)[0], preprocess(train, far)[0])

    def test_output_is_finite_float32_with_one_column_per_category(self):
        train = frame([1.0, np.nan, 3.0], [np.nan] * 3, ["a", "b", "a"])
        test = frame([np.nan], [5.0], ["c"])
        tr, te = preprocess(train, test)
        self.assertEqual(tr.shape, (3, 5))   # x, gap, cat_a, cat_b, cat_c
        self.assertEqual(te.shape, (1, 5))
        self.assertEqual(tr.dtype, np.float32)
        self.assertTrue(np.isfinite(tr).all() and np.isfinite(te).all())


class LoopTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.X = pd.DataFrame({"a": rng.normal(size=200), "b": rng.normal(size=200)})
        # 타깃의 크기와 위치를 일부러 옮겨 둔다: 루프가 타깃 표준화를 되돌려야 통과한다
        self.y = 100 + 5 * self.X["a"].to_numpy()

    def run_loop(self, seed=0):
        return mlp_fit_predict(self.X[:150], self.y[:150], self.X[150:], PARAMS, seed,
                               model_cls=Linear)

    def test_predictions_are_on_the_original_target_scale(self):
        pred = self.run_loop()
        self.assertEqual(pred.shape, (50,))
        # 입력이 정규분위수 변환되므로 꼬리에서 약간의 오차는 남는다
        self.assertLess(np.abs(pred - self.y[150:]).mean(), 1.0)

    def test_same_seed_same_predictions(self):
        np.testing.assert_array_equal(self.run_loop(3), self.run_loop(3))

    def test_wrong_output_shape_is_rejected(self):
        class Column(Linear):
            def forward(self, x):
                return super().forward(x)[:, None]

        with self.assertRaises(ValueError):
            mlp_fit_predict(self.X[:150], self.y[:150], self.X[150:], PARAMS, 0, model_cls=Column)


if __name__ == "__main__":
    unittest.main()
