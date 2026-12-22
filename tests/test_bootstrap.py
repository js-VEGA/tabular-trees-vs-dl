import unittest

import numpy as np

from src.bootstrap import paired_region_bootstrap, seed_mean_abs_error


class SeedErrorTest(unittest.TestCase):
    def test_averages_absolute_error_not_predictions(self):
        # 예측 평균(=1)의 오차는 0이지만 시드별 절대오차의 평균은 1이다
        preds = np.array([[0.0], [2.0]])
        np.testing.assert_allclose(seed_mean_abs_error([1.0], preds), [1.0])


class BootstrapTest(unittest.TestCase):
    def test_constant_difference_has_zero_width_interval(self):
        regions = np.repeat(["a", "b", "c"], 4)
        b = np.arange(12.0)
        diff, lo, hi = paired_region_bootstrap(regions, b + 0.5, b, n_resamples=200)
        self.assertAlmostEqual(diff, 0.5)
        self.assertAlmostEqual(lo, 0.5)
        self.assertAlmostEqual(hi, 0.5)

    def test_resamples_whole_regions_not_rows(self):
        # 지역이 둘이고 차이가 0, 1이면 재표본 평균은 0, 0.5, 1 뿐이다
        regions = np.repeat(["a", "b"], 50)
        a = np.repeat([0.0, 1.0], 50)
        diff, lo, hi = paired_region_bootstrap(regions, a, np.zeros(100), n_resamples=2000)
        self.assertAlmostEqual(diff, 0.5)
        self.assertEqual((lo, hi), (0.0, 1.0))

    def test_regions_of_unequal_size_weight_by_rows(self):
        regions = np.array(["a", "a", "a", "b"])
        diff, _, _ = paired_region_bootstrap(regions, np.array([0.0, 0, 0, 4]), np.zeros(4), 100)
        self.assertAlmostEqual(diff, 1.0)

    def test_same_seed_same_interval(self):
        rng = np.random.default_rng(1)
        regions = np.repeat(np.arange(20), 3)
        a, b = rng.random(60), rng.random(60)
        self.assertEqual(paired_region_bootstrap(regions, a, b, 500, seed=7),
                         paired_region_bootstrap(regions, a, b, 500, seed=7))

    def test_length_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            paired_region_bootstrap(["a", "b"], [1.0], [1.0, 2.0], 10)


if __name__ == "__main__":
    unittest.main()
