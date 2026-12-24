"""재현 확장 실행 코드 테스트. 실제 데이터 없이 합성 CSV와 가짜 실행 함수로 돈다."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch

from src.repro import (append_row, build_nn, build_tree, draw_configs, estimate_hours, load_config, load_split,
                       read_rows, run_grid, run_nn, time_grid, check_budget, to_json)
from src.tune import sample_params

CFG = load_config("configs/repro.yaml")
SMALL = {**CFG, "datasets": ["toy"], "seeds": [0], "conditions": ["base"], "n_iter": 3}


def write_toy(folder):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(9000, 3))
    df = pd.DataFrame(X, columns=["a", "b", "c"])
    df["target"] = np.where(X[:, 0] + 0.1 * rng.normal(size=9000) > 0, "p", "n")
    df.to_csv(Path(folder) / "toy.csv", index=False)


class ConfigTest(unittest.TestCase):
    def test_first_config_is_the_default_and_the_rest_follow_the_seed(self):
        for model, spec in CFG["models"].items():
            first, again, other = (draw_configs(CFG, model, s) for s in (0, 0, 1))
            self.assertEqual(len(first), 10)
            self.assertEqual(first[0], spec["default"])
            self.assertEqual(first, again)
            self.assertNotEqual(first[1:], other[1:])

    def test_last_bit_differences_between_machines_do_not_change_a_config(self):
        def nudged(space, rng):
            return {k: float(np.nextafter(v, 9)) if isinstance(v, float) and v else v
                    for k, v in sample_params(space, rng).items()}

        for model in CFG["models"]:
            here = draw_configs(CFG, model, 1)
            with mock.patch("src.repro.sample_params", nudged):
                self.assertEqual(to_json(here), to_json(draw_configs(CFG, model, 1)))

    def test_every_drawn_config_builds_a_working_model(self):
        rng = np.random.default_rng(0)
        X, y = rng.normal(size=(120, 4)), np.arange(120) % 2
        for seed in CFG["seeds"]:
            for model in ("MLP", "FT-Transformer"):
                for params in draw_configs(CFG, model, seed):
                    out = build_nn(model, 4, params)(torch.zeros(2, 4))
                    self.assertEqual(tuple(out.shape), (2,))
            for model in ("HistGBT", "RandomForest"):
                for params in draw_configs(CFG, model, seed):
                    build_tree(model, params, seed).fit(X, y)

    def test_token_width_is_a_multiple_of_the_head_count(self):
        for seed in range(20):
            for p in draw_configs(CFG, "FT-Transformer", seed):
                self.assertEqual(p["d_token"] % p["n_heads"], 0)
                self.assertTrue(64 <= p["d_token"] <= 512)


class DataTest(unittest.TestCase):
    def test_rotation_changes_inputs_but_keeps_labels_and_distances(self):
        with tempfile.TemporaryDirectory() as d:
            write_toy(d)
            base, rot = (load_split(d, "toy", 0, c) for c in ("base", "rot"))
        for part, n in (("train", 4000), ("val", 1000), ("test", 3000)):
            (Xb, yb), (Xr, yr) = base[part], rot[part]
            self.assertEqual(Xb.shape, (n, 3))
            np.testing.assert_array_equal(yb, yr)
            self.assertFalse(np.allclose(Xb, Xr))
            np.testing.assert_allclose(np.linalg.norm(Xb, axis=1), np.linalg.norm(Xr, axis=1))

    def test_a_dataset_that_is_too_small_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            write_toy(d)
            pd.read_csv(Path(d) / "toy.csv").head(5000).to_csv(Path(d) / "toy.csv", index=False)
            with self.assertRaises(ValueError):
                load_split(d, "toy", 0, "base")


class StoreTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        write_toy(self.tmp.name)
        self.path = Path(self.tmp.name) / "runs.csv"
        self.calls = []

    def runner(self, model, params, split, seed):
        self.calls.append((model, params))
        return {"val_accuracy": 0.5, "test_accuracy": 0.5, "seconds": 100.0, "device": "fake"}

    def grid(self, **kw):
        return run_grid(SMALL, ["HistGBT"], self.path, self.tmp.name, kw.pop("runner", self.runner), **kw)

    def test_finished_runs_are_skipped_after_a_restart(self):
        def dies_on_third(*args):
            if len(self.calls) == 2:
                raise KeyboardInterrupt
            return self.runner(*args)

        with self.assertRaises(KeyboardInterrupt):
            self.grid(runner=dies_on_third)
        self.assertEqual(len(read_rows(self.path)), 2)
        self.grid()
        self.assertEqual(len(self.calls), 3)
        self.assertEqual(sorted(read_rows(self.path)["trial"]), [0, 1, 2])

    def test_a_row_cut_off_in_the_middle_is_run_again(self):
        self.grid()
        text = self.path.read_bytes()
        self.path.write_bytes(text[:-10])
        self.grid()
        self.assertEqual(len(self.calls), 4)
        self.assertEqual(sorted(read_rows(self.path)["trial"]), [0, 1, 2])

    def test_rows_from_other_settings_are_not_mixed_in(self):
        self.grid()
        changed = {**SMALL, "models": {**CFG["models"], "HistGBT": {"default": {"max_iter": 7}, "space": {}}}}
        with self.assertRaises(ValueError):
            run_grid(changed, ["HistGBT"], self.path, self.tmp.name, self.runner)

    def test_no_new_run_starts_once_the_time_limit_is_used_up(self):
        self.grid(max_hours=150 / 3600)
        self.assertEqual(len(self.calls), 2)
        self.grid(max_hours=150 / 3600)  # 다시 시작해도 앞에서 쓴 시간을 센다
        self.assertEqual(len(self.calls), 2)

    def test_append_keeps_columns_in_order(self):
        append_row(self.path, {"a": 1, "b": "x,y"})
        append_row(self.path, {"b": "z", "a": 2})
        self.assertEqual(read_rows(self.path).to_dict("list"), {"a": [1, 2], "b": ["x,y", "z"]})


class NeuralRunTest(unittest.TestCase):
    def test_one_run_records_both_epochs_and_both_accuracies(self):
        cfg = {**SMALL, "training": {**CFG["training"], "max_epochs": 2}}
        params = {**CFG["models"]["MLP"]["default"], "width": 16, "lr": 0.01}
        with tempfile.TemporaryDirectory() as d:
            write_toy(d)
            split = load_split(d, "toy", 0, "base")
        row = run_nn(cfg, "MLP", params, split, 0, "cpu")
        self.assertEqual(row["stopped_epoch"], 2)
        self.assertIn(row["best_epoch"], (1, 2))
        self.assertGreater(row["val_accuracy"], 0.8)
        self.assertGreater(row["test_accuracy"], 0.8)
        again = run_nn(cfg, "MLP", params, split, 0, "cpu")
        self.assertEqual(row["val_loss"], again["val_loss"])


class TimingTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        write_toy(self.tmp.name)
        self.path = Path(self.tmp.name) / "timing.csv"
        small = {"default": {**CFG["models"]["MLP"]["default"], "width": 16},
                 "space": {**CFG["models"]["MLP"]["space"], "width": {"int": [16, 32]}}}
        self.cfg = {**SMALL, "seeds": [0, 1], "conditions": ["base", "rot"], "models": {"MLP": small}}

    def test_times_each_distinct_config_once_and_never_scores_accuracy(self):
        time_grid(self.cfg, ["MLP"], self.path, self.tmp.name, "cpu")
        rows = read_rows(self.path)
        self.assertEqual(len(rows), 5)                 # 기본 1개 + 시드마다 2개
        self.assertEqual(rows["runs"].sum(), 12)       # 시드 2 x 조건 2 x 탐색 3
        self.assertFalse([c for c in rows if "acc" in c or "test" in c])

    def test_estimate_assumes_every_run_uses_all_epochs(self):
        rows = pd.DataFrame({"epoch_seconds": [1.0, 2.0], "runs": [4, 2]})
        self.assertAlmostEqual(estimate_hours(rows, 300), 8 * 300 / 3600)

    def test_main_run_needs_a_complete_timing_below_the_limit(self):
        with self.assertRaises(ValueError):            # 아직 안 쟀다
            check_budget(self.cfg, ["MLP"], self.path, "cpu")
        time_grid(self.cfg, ["MLP"], self.path, self.tmp.name, "cpu")
        check_budget(self.cfg, ["MLP"], self.path, "cpu")
        with self.assertRaises(ValueError):            # 다른 장치에서 잰 값
            check_budget(self.cfg, ["MLP"], self.path, "Tesla T4")
        over = {**self.cfg, "training": {**CFG["training"], "max_hours": 1e-9}}
        with self.assertRaises(ValueError):            # 상한 초과
            check_budget(over, ["MLP"], self.path, "cpu")
        lines = self.path.read_text(encoding="utf-8").splitlines(keepends=True)
        self.path.write_text("".join(lines[:-1]), encoding="utf-8")
        with self.assertRaises(ValueError):            # 일부만 쟀다
            check_budget(self.cfg, ["MLP"], self.path, "cpu")


if __name__ == "__main__":
    unittest.main()
