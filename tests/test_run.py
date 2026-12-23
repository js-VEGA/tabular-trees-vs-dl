import unittest

import numpy as np
import pandas as pd

from src.run import run_compare, run_leak2x2, verdict
from src.splits import month_add

CFG = {"data": {"region_col": "r", "month_col": "m"},
       "split": {"test_origins": [202501, 202502], "horizon": 12, "group_folds": 5,
                 "leaky_train_max": 202412},
       "tuning": {"n_iter": 2, "space": {"lightgbm": {"k": {"choice": [1]}}}},
       "seeds": [0, 1], "bootstrap": {"n_resamples": 100}}


def panel():
    months = [month_add(202301, i) for i in range(26)]  # 202301 ~ 202502
    df = pd.DataFrame({"r": np.repeat([f"R{i}" for i in range(10)], len(months)), "m": months * 10})
    df["g12"] = 1.0
    df["a"], df["b"] = df["m"].astype(float), 0.0
    return df


def fit_predict(X_train, y_train, X_test, params, seed):
    """feature가 2개(누수 포함)면 오차 0.25, 1개면 0.5. 학습에 2024-12까지 쓰면 0.125 더 좋다."""
    error = 0.25 if X_train.shape[1] == 2 else 0.5
    if "a" in X_train and X_train["a"].max() == 202412:
        error -= 0.125
    return np.full(len(X_test), 1.0 + error)


class Leak2x2Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mae, cls.diff, cls.search = run_leak2x2(panel(), ["a", "b"], ["a"], CFG, fit_predict)

    def cell(self, model, split, features):
        m = self.mae
        return m[(m.model == model) & (m.split == split) & (m.features == features)].mae.item()

    def test_four_lightgbm_cells_use_their_own_split_and_features(self):
        self.assertAlmostEqual(self.cell("LightGBM", "leaky", 2), 0.125)
        self.assertAlmostEqual(self.cell("LightGBM", "leaky", 1), 0.375)
        self.assertAlmostEqual(self.cell("LightGBM", "rolling", 2), 0.25)
        self.assertAlmostEqual(self.cell("LightGBM", "rolling", 1), 0.5)

    def test_every_row_of_the_table_has_the_same_test_rows(self):
        self.assertEqual(set(self.mae.n_test), {20})

    def test_baselines_are_reported_for_both_splits(self):
        for split in ["leaky", "rolling"]:
            self.assertAlmostEqual(self.cell("zero_growth", split, 0), 1.0)
            self.assertAlmostEqual(self.cell("train_mean", split, 0), 0.0)

    def test_contrasts_follow_the_recorded_direction(self):
        d = self.diff.set_index("contrast")["diff"]
        self.assertAlmostEqual(d["feature_leak@leaky"], -0.25)    # MAE(80) - MAE(58)
        self.assertAlmostEqual(d["feature_leak@rolling"], -0.25)
        self.assertAlmostEqual(d["split@2"], -0.125)             # MAE(기존) - MAE(재학습)
        self.assertAlmostEqual(d["split@1"], -0.125)

    def test_tuning_is_repeated_per_origin_and_seed(self):
        # (기존 1회 + 매월 2회) x feature 2묶음 x 시드 2
        self.assertEqual(len(self.search), 12)


CFG3 = {"data": {"region_col": "r", "month_col": "m"},
        "split": {"test_origins": [202501, 202502], "horizon": 12, "group_folds": 5,
                  "leaky_train_max": 202412},
        "tuning": {"n_iter": 2, "space": {"s": {"k": {"choice": [1]}}}},
        "seeds": [0, 1], "bootstrap": {"n_resamples": 100}}


def constant_error(error):
    """타깃이 항상 1.0이므로 MAE가 정확히 error인 모델."""
    def fit_predict(X_train, y_train, X_test, params, seed):
        return np.full(len(X_test), 1.0 + error)
    return fit_predict


FAKE_MODELS = {"LightGBM": ("s", constant_error(0.25), False),
               "RandomForest": ("s", constant_error(0.5), False),
               "MLP": ("s", constant_error(1.0), False)}


class CompareTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mae, cls.diff, cls.search = run_compare(panel(), ["a"], CFG3, FAKE_MODELS)

    def mae_of(self, model, ev):
        m = self.mae
        return m[(m.model == model) & (m["evaluation"] == ev)].mae.item()

    def test_each_model_and_baseline_is_reported_for_both_evaluations(self):
        self.assertEqual(len(self.mae), 5 * 2)
        for ev in ["time", "region"]:
            self.assertAlmostEqual(self.mae_of("LightGBM", ev), 0.25)
            self.assertAlmostEqual(self.mae_of("RandomForest", ev), 0.5)
            self.assertAlmostEqual(self.mae_of("MLP", ev), 1.0)
            self.assertAlmostEqual(self.mae_of("zero_growth", ev), 1.0)
            self.assertAlmostEqual(self.mae_of("train_mean", ev), 0.0)

    def test_time_evaluation_tests_the_origins_and_region_evaluation_tests_every_row_once(self):
        n = self.mae.set_index(["model", "evaluation"]).n_test
        self.assertEqual(n["LightGBM", "time"], 20)       # 원점 2개 x 지역 10개
        self.assertEqual(n["LightGBM", "region"], 260)    # 지역 10개 x 월 26개
        self.assertEqual(set(self.mae.groupby("evaluation").n_test.nunique()), {1})  # 평가마다 모델 모두 같은 테스트 행

    def test_contrasts_follow_the_recorded_direction(self):
        d = self.diff.set_index(["evaluation", "contrast"])["diff"]
        for ev in ["time", "region"]:
            self.assertAlmostEqual(d[ev, "MLP-LightGBM"], 0.75)
            self.assertAlmostEqual(d[ev, "MLP-RandomForest"], 0.5)
            self.assertAlmostEqual(d[ev, "RandomForest-LightGBM"], 0.25)
            self.assertAlmostEqual(d[ev, "LightGBM-zero_growth"], -0.75)   # 모델 - baseline
            self.assertAlmostEqual(d[ev, "LightGBM-train_mean"], 0.25)

    def test_tuning_is_repeated_per_split_and_seed(self):
        # 모델 3 x (시간 2 + 지역 5) x 시드 2
        self.assertEqual(len(self.search), 42)
        self.assertEqual(set(self.search.groupby(["model", "evaluation"]).size()), {2 * 2, 5 * 2})


class VerdictTest(unittest.TestCase):
    def test_interval_containing_zero_is_inconclusive(self):
        self.assertEqual(verdict(-0.1, 0.1), "차이를 확인하지 못함")
        self.assertEqual(verdict(0.0, 0.1), "차이를 확인하지 못함")
        self.assertEqual(verdict(0.1, 0.2), "차이 있음")
        self.assertEqual(verdict(-0.2, -0.1), "차이 있음")


if __name__ == "__main__":
    unittest.main()
