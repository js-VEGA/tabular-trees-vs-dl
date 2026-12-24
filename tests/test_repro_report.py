"""0002의 성공 기준을 그대로 계산하는지 확인한다. 수치는 전부 손으로 만든 예시다."""
import unittest

import pandas as pd

from src.repro_report import accuracy_table, epoch_table, select, verdicts

DATASETS = ["d1", "d2", "d3", "d4", "d5"]
CFG = {"datasets": DATASETS, "seeds": [0, 1], "conditions": ["base", "rot"], "n_iter": 2}
FT, HGB, RF, MLP = "FT-Transformer", "HistGBT", "RandomForest", "MLP"


def rows(score=None):
    """score(dataset, seed, condition, model) -> test accuracy. 탐색 0번이 validation이 높다."""
    score = score or (lambda d, s, c, m: {FT: 0.80, HGB: 0.85, RF: 0.84, MLP: 0.7}[m]
                      - (0.1 if c == "rot" and m in (HGB, RF) else 0))
    out = []
    for d in DATASETS:
        for s in (0, 1):
            for c in ("base", "rot"):
                for m in (FT, HGB, RF, MLP):
                    nn = m in (FT, MLP)
                    for t in (0, 1):
                        out.append({"dataset": d, "seed": s, "condition": c, "model": m, "trial": t,
                                    "val_accuracy": 0.9 - 0.1 * t - (0.01 if m == RF else 0),
                                    "test_accuracy": score(d, s, c, m) if t == 0 else 0.99,
                                    "stopped_epoch": (300 if t else 100) if nn else None,
                                    "best_epoch": 60 if nn else None})
    return pd.DataFrame(out)


class SelectTest(unittest.TestCase):
    def test_config_is_chosen_by_validation_not_test(self):
        self.assertTrue((select(rows(), CFG)["trial"] == 0).all())

    def test_ties_go_to_the_earlier_trial_and_to_histgbt(self):
        r = rows()
        r["val_accuracy"] = 0.9
        best = select(r.iloc[::-1], CFG)
        self.assertTrue((best["trial"] == 0).all())
        table = accuracy_table(best, CFG)
        self.assertAlmostEqual(table.loc["d1", "트리_base"], 0.85)

    def test_tree_is_the_one_with_higher_validation(self):
        r = rows()
        r.loc[r["model"] == RF, "val_accuracy"] += 0.05
        self.assertAlmostEqual(accuracy_table(select(r, CFG), CFG).loc["d1", "트리_base"], 0.84)

    def test_a_cell_with_missing_trials_is_not_reported(self):
        r = rows()
        drop = (r["dataset"] == "d1") & (r["seed"] == 1) & (r["model"] == FT) & (r["condition"] == "rot") & (r["trial"] == 1)
        table = accuracy_table(select(r[~drop], CFG), CFG)
        self.assertTrue(pd.isna(table.loc["d1", "FT-Transformer_rot"]))
        self.assertFalse(pd.isna(table.loc["d1", "FT-Transformer_base"]))
        v = verdicts(table)
        self.assertEqual(v["기본"], "트리 우위 방향 재현")
        self.assertIn("미실행", v["회전"])

    def test_a_diverged_trial_loses_to_a_finished_one(self):
        r = rows()
        r.loc[r["trial"] == 0, "val_accuracy"] = float("nan")
        self.assertTrue((select(r, CFG)["trial"] == 1).all())

    def test_duplicate_rows_are_rejected(self):
        r = rows()
        with self.assertRaises(ValueError):
            select(pd.concat([r, r.head(1)]), CFG)


class VerdictTest(unittest.TestCase):
    def verdict(self, score):
        return verdicts(accuracy_table(select(rows(score), CFG), CFG))

    def test_both_directions_reproduced(self):
        self.assertEqual(self.verdict(None), {"기본": "트리 우위 방향 재현", "회전": "트리가 회전에 더 약한 방향 재현"})

    def test_three_of_five_is_not_enough(self):
        def score(d, s, c, m):
            return 0.8 + ((0.05 if d in DATASETS[:3] else -0.01) if m in (HGB, RF) else 0)
        self.assertEqual(self.verdict(score)["기본"], "재현하지 못함")

    def test_four_of_five_with_a_negative_mean_is_not_enough(self):
        def score(d, s, c, m):
            return 0.8 + ((0.001 if d != "d5" else -0.1) if m in (HGB, RF) else 0)
        self.assertEqual(self.verdict(score)["기본"], "재현하지 못함")

    def test_equal_accuracy_counts_for_base_but_equal_drop_does_not(self):
        def score(d, s, c, m):
            return 0.8 + (0.05 if d == "d5" and m in (HGB, RF) and c == "base" else 0)
        v = self.verdict(score)
        self.assertEqual(v["기본"], "트리 우위 방향 재현")
        self.assertEqual(v["회전"], "재현하지 못함")


class EpochTest(unittest.TestCase):
    def test_share_of_runs_that_reached_the_limit(self):
        table = epoch_table(rows(), 300).set_index(["model", "condition"])
        self.assertEqual(sorted(set(table.index.get_level_values(0))), [FT, MLP])
        self.assertEqual(table.loc[(FT, "base"), "runs"], 20)
        self.assertEqual(table.loc[(FT, "base"), "hit_max_epochs"], 10)
        self.assertAlmostEqual(table.loc[(FT, "base"), "hit_max_share"], 0.5)


if __name__ == "__main__":
    unittest.main()
