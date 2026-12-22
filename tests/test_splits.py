import unittest

import numpy as np
import pandas as pd

from src.splits import (assert_no_label_overlap, leaky_split, month_add,
                        region_group_splits, rolling_origin_splits)


def rows(n_regions=10, first=202212, n_months=31):
    origins = [month_add(first, i) for i in range(n_months)]
    return pd.DataFrame({"r": np.repeat([f"R{i}" for i in range(n_regions)], n_months),
                         "m": origins * n_regions})


class OverlapAssertTest(unittest.TestCase):
    def test_exactly_horizon_apart_passes(self):
        assert_no_label_overlap([202401], [202501], horizon=12)

    def test_one_month_short_fails(self):
        with self.assertRaises(AssertionError):
            assert_no_label_overlap([202402], [202501], horizon=12)

    def test_empty_side_fails(self):
        with self.assertRaises(AssertionError):
            assert_no_label_overlap([], [202501], horizon=12)


class RollingTest(unittest.TestCase):
    def test_each_test_month_trains_up_to_t_minus_horizon(self):
        df = rows()
        got = list(rolling_origin_splits(df, "m", [202501, 202506], horizon=12))
        self.assertEqual([t for t, _, _ in got], [202501, 202506])
        for t, tr, te in got:
            self.assertEqual(df.iloc[tr]["m"].max(), month_add(t, -12))
            self.assertEqual(set(df.iloc[te]["m"]), {t})
        self.assertEqual(len(got[0][1]), 14 * 10)
        self.assertEqual(len(got[1][1]), 19 * 10)


class GroupTest(unittest.TestCase):
    def test_regions_never_shared_and_every_row_tested_once(self):
        df = rows()
        tested = []
        for tr, te in region_group_splits(df, "r", 5):
            self.assertFalse(set(df.iloc[tr]["r"]) & set(df.iloc[te]["r"]))
            tested.extend(te)
        self.assertEqual(sorted(tested), list(range(len(df))))


class LeakyTest(unittest.TestCase):
    def test_leaky_split_reproduces_old_design(self):
        df = rows()
        tr, te = leaky_split(df, "m", 202412, [202501, 202506])
        self.assertEqual(df.iloc[tr]["m"].max(), 202412)
        self.assertEqual(set(df.iloc[te]["m"]), {202501, 202506})


if __name__ == "__main__":
    unittest.main()
