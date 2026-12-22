import unittest

import numpy as np

from src.baseline import train_mean, zero_growth


class BaselineTest(unittest.TestCase):
    def test_zero_growth_predicts_zero_for_every_test_row(self):
        np.testing.assert_array_equal(zero_growth([0.5, -0.1], 3), [0.0, 0.0, 0.0])

    def test_train_mean_uses_only_training_target(self):
        np.testing.assert_allclose(train_mean([0.1, 0.2, 0.6], 2), [0.3, 0.3])


if __name__ == "__main__":
    unittest.main()
