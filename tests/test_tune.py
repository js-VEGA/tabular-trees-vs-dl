import unittest

import numpy as np
import pandas as pd

from src.tune import random_search, sample_params

SPACE = {"c": {"choice": [1, 2]}, "u": {"uniform": [0.0, 1.0]}, "l": {"loguniform": [1e-4, 1e-1]}}


def data():
    X = pd.DataFrame({"x": np.arange(20.0)})
    return X, np.full(20, 3.0), np.repeat(np.arange(5), 4)


class SampleTest(unittest.TestCase):
    def test_values_stay_inside_the_space(self):
        rng = np.random.default_rng(0)
        for _ in range(100):
            p = sample_params(SPACE, rng)
            self.assertIn(p["c"], [1, 2])
            self.assertTrue(0.0 <= p["u"] <= 1.0)
            self.assertTrue(1e-4 <= p["l"] <= 1e-1)

    def test_integer_kinds_stay_inside_their_range(self):
        space = {"i": {"int": [1, 3]}, "s": {"int_step": [64, 512, 8]}, "g": {"int_loguniform": [1.5, 50.5]},
                 "n": {"int_normal": [31, 5]}, "e": {"lognormal": [0.01, 10.0]}}
        rng = np.random.default_rng(0)
        draws = [sample_params(space, rng) for _ in range(500)]
        self.assertEqual({d["i"] for d in draws}, {1, 2, 3})
        self.assertTrue(all(d["s"] % 8 == 0 and 64 <= d["s"] <= 512 for d in draws))
        self.assertTrue(all(isinstance(d["g"], int) and 2 <= d["g"] <= 50 for d in draws))
        self.assertAlmostEqual(np.mean([d["n"] for d in draws]), 31, delta=1)
        self.assertAlmostEqual(np.median(np.log([d["e"] for d in draws])), np.log(0.01), delta=0.4)

    def test_weighted_choice_follows_the_probabilities_and_keeps_types(self):
        space = {"w": {"weighted": {"values": [None, 2], "p": [0.1, 0.9]}}}
        rng = np.random.default_rng(0)
        draws = [sample_params(space, rng)["w"] for _ in range(1000)]
        self.assertAlmostEqual(draws.count(None) / 1000, 0.1, delta=0.03)
        self.assertEqual(set(draws), {None, 2})

    def test_unknown_kind_is_rejected(self):
        with self.assertRaises(ValueError):
            sample_params({"a": {"normal": [0, 1]}}, np.random.default_rng(0))


class SearchTest(unittest.TestCase):
    def test_picks_the_config_with_lowest_mae(self):
        X, y, groups = data()

        def fit_predict(X_tr, y_tr, X_te, params, seed):
            return np.full(len(X_te), params["pred"])

        best, history = random_search(X, y, groups, fit_predict, {"pred": {"choice": [0.0, 3.0, 9.0]}},
                                      n_iter=30, n_splits=5, seed=0)
        self.assertEqual(best, {"pred": 3.0})
        self.assertEqual(len(history), 30)
        self.assertAlmostEqual(min(h["mae"] for h in history), 0.0)

    def test_validation_regions_are_never_in_the_training_fold(self):
        X, y, groups = data()
        seen = []

        def fit_predict(X_tr, y_tr, X_te, params, seed):
            seen.append((set(groups[X_tr.index]), set(groups[X_te.index])))
            return np.zeros(len(X_te))

        random_search(X, y, groups, fit_predict, SPACE, n_iter=1, n_splits=5, seed=0)
        self.assertEqual(len(seen), 5)
        for train, valid in seen:
            self.assertFalse(train & valid)


if __name__ == "__main__":
    unittest.main()
