import unittest

import numpy as np
import pandas as pd

from src.models import lgbm_fit_predict, rf_fit_predict


def data(n=200):
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"x": rng.random(n), "gap": rng.random(n),
                      "cat": pd.Categorical(rng.choice(["서울", "부산"], n), categories=["부산", "서울", "제주"])})
    y = X["x"].to_numpy() + (X["cat"] == "서울").to_numpy()
    X.loc[::7, "gap"] = np.nan
    return X, y


class TreeTest(unittest.TestCase):
    def check(self, fit_predict, params):
        X, y = data()
        pred = fit_predict(X[:150], y[:150], X[150:], params, seed=0)
        self.assertEqual(pred.shape, (50,))
        self.assertLess(np.abs(pred - y[150:]).mean(), 0.15)
        np.testing.assert_array_equal(pred, fit_predict(X[:150], y[:150], X[150:], params, seed=0))

    def test_lightgbm_learns_with_category_and_missing_values(self):
        self.check(lgbm_fit_predict, {"n_estimators": 200, "learning_rate": 0.05, "num_leaves": 15,
                                      "min_child_samples": 5})

    def test_random_forest_learns_with_category_and_missing_values(self):
        self.check(rf_fit_predict, {"n_estimators": 100, "max_features": 1.0, "min_samples_leaf": 1})


if __name__ == "__main__":
    unittest.main()
