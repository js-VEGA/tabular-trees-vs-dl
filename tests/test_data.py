import unittest

import numpy as np
import pandas as pd

from src.data import add_growth, feature_columns

CFG = {"region_col": "r", "month_col": "m", "level_col": "y", "categorical": ["광역"]}


def months(start, n):
    y, mo = divmod(start, 100)
    return [(y + (mo - 1 + i) // 12) * 100 + (mo - 1 + i) % 12 + 1 for i in range(n)]


def panel(n=36):
    # 지역 A는 매년 2배, 지역 B는 일정
    ms = months(202201, n)
    a = [1.0 * 2 ** (i // 12) for i in range(n)]
    return pd.DataFrame({"r": ["A"] * n + ["B"] * n, "m": ms * 2, "y": a + [5.0] * n})


class GrowthTest(unittest.TestCase):
    def test_g12_is_next_12_over_previous_12(self):
        out = add_growth(panel(), CFG).set_index(["r", "m"])
        self.assertAlmostEqual(out.loc[("A", 202212), "g12"], 1.0)
        self.assertAlmostEqual(out.loc[("B", 202212), "g12"], 0.0)

    def test_g12_missing_without_full_windows(self):
        out = add_growth(panel(), CFG).set_index(["r", "m"])
        self.assertTrue(np.isnan(out.loc[("A", 202211), "g12"]))  # 이전 12개월 부족
        self.assertTrue(np.isnan(out.loc[("A", 202401), "g12"]))  # 다음 12개월 부족

    def test_persist12_is_previous_growth(self):
        out = add_growth(panel(), CFG).set_index(["r", "m"])
        self.assertAlmostEqual(out.loc[("A", 202312), "persist12"], 1.0)
        self.assertTrue(np.isnan(out.loc[("A", 202311), "persist12"]))

    def test_row_order_does_not_matter(self):
        shuffled = panel().sample(frac=1, random_state=0)
        out = add_growth(shuffled, CFG).set_index(["r", "m"])
        self.assertAlmostEqual(out.loc[("A", 202212), "g12"], 1.0)

    def test_gap_in_months_is_rejected(self):
        df = panel()
        with self.assertRaises(ValueError):
            add_growth(df[df["m"] != 202206], CFG)


class FeatureTest(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({"r": ["A"], "m": [202201], "y": [1.0], "광역": ["x"],
                                "메모": ["txt"], "y_lead_1": [2.0], "good": [1.0], "snap": [3.0]})
        self.cfg = {"drop_exact": ["r", "m", "y"], "drop_prefix": ["y_lead_"], "leaky": ["snap"]}

    def test_all_features_keep_leaky_columns(self):
        got = feature_columns(self.df, self.cfg, ["광역"], include_leaky=True)
        self.assertEqual(got, ["광역", "good", "snap"])

    def test_clean_features_drop_leaky_columns(self):
        got = feature_columns(self.df, self.cfg, ["광역"], include_leaky=False)
        self.assertEqual(got, ["광역", "good"])

    def test_misspelled_leaky_name_is_rejected(self):
        self.cfg["leaky"] = ["snapp"]
        with self.assertRaises(ValueError):
            feature_columns(self.df, self.cfg, ["광역"], include_leaky=False)


if __name__ == "__main__":
    unittest.main()
