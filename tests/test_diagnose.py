import unittest

import numpy as np

from src.diagnose import same_month_mean


class SameMonthMeanTest(unittest.TestCase):
    def test_uses_only_training_rows_of_the_same_month(self):
        months = np.array([1, 1, 2, 2, 1, 2])
        y = np.array([1.0, 3.0, 10.0, 20.0, 99.0, 99.0])
        pred = same_month_mean(months, y, np.array([0, 1, 2, 3]), np.array([4, 5]))
        np.testing.assert_allclose(pred, [2.0, 15.0])

    def test_month_missing_from_training_is_an_error(self):
        with self.assertRaises(ValueError):
            same_month_mean(np.array([1, 2]), np.array([0.0, 0.0]), np.array([0]), np.array([1]))


if __name__ == "__main__":
    unittest.main()
