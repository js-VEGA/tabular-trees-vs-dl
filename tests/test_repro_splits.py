"""분할 확인 테스트: 라벨은 정확히, 입력은 허용 오차 안에서 같아야 한다."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import yaml

from src import repro
from src.repro_splits import check_splits, difference, fingerprint, write_splits
from tests.test_repro import CFG, write_toy

TOL = CFG["splits"]["tolerance"]


def split():
    rng = np.random.default_rng(0)
    return {part: (rng.normal(size=(n, 3)), np.arange(n) % 2)
            for part, n in (("train", 4000), ("val", 1000), ("test", 3000))}


class FingerprintTest(unittest.TestCase):
    def changed(self, edit, part="train"):
        s = split()
        X, y = (a.copy() for a in s[part])
        edit(X, y)
        return difference(fingerprint(split()), fingerprint({**s, part: (X, y)}), TOL)

    def test_rounding_noise_is_accepted(self):
        def edit(X, y):
            X += 1e-12
        self.assertIsNone(self.changed(edit))

    def test_one_changed_value_is_found_in_every_part(self):
        def edit(X, y):
            X[7, 1] += 1e-4
        for part in ("train", "val", "test"):
            self.assertIn(part, self.changed(edit, part))

    def test_swapping_two_rows_with_the_same_label_is_found(self):
        def edit(X, y):
            X[[0, 2]] = X[[2, 0]]
        self.assertIn("입력", self.changed(edit))

    def test_one_flipped_label_is_found(self):
        def edit(X, y):
            y[3] = 1 - y[3]
        self.assertIn("라벨", self.changed(edit))

    def test_a_different_number_of_features_is_found(self):
        a = fingerprint(split())
        b = fingerprint({p: (X[:, :2], y) for p, (X, y) in split().items()})
        self.assertIn("입력", difference(a, b, TOL))

    def test_missing_values_never_pass(self):
        def edit(X, y):
            X[0, 0] = np.nan
        self.assertIn("입력", self.changed(edit))


class CheckTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        write_toy(self.dir)
        self.path = self.dir / "splits.json"
        self.cfg = {**CFG, "datasets": ["toy"], "splits": {"path": str(self.path), "tolerance": TOL}}
        quiet = contextlib.redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def tamper(self):
        saved = json.loads(self.path.read_text(encoding="utf-8"))
        saved["splits"]["toy/1/rot"]["val"]["x"][0] += 1e-3
        self.path.write_text(json.dumps(saved), encoding="utf-8")

    def test_the_same_data_passes_for_every_seed_and_condition(self):
        write_splits(self.cfg, self.dir)
        self.assertEqual(check_splits(self.cfg, self.dir), 4)

    def test_a_different_split_is_named_and_rejected(self):
        write_splits(self.cfg, self.dir)
        self.tamper()
        with self.assertRaisesRegex(ValueError, "toy/1/rot"):
            check_splits(self.cfg, self.dir)

    def test_a_reference_that_misses_a_split_is_rejected(self):
        write_splits({**self.cfg, "seeds": [0]}, self.dir)
        with self.assertRaises(ValueError):
            check_splits(self.cfg, self.dir)

    def test_no_reference_is_rejected(self):
        with self.assertRaises(ValueError):
            check_splits(self.cfg, self.dir)

    def test_main_runs_refuse_to_start_on_different_splits(self):
        write_splits(self.cfg, self.dir)
        self.tamper()
        config = self.dir / "toy.yaml"
        config.write_text(yaml.safe_dump(self.cfg), encoding="utf-8")
        for task in ("trees", "nn"):
            argv = ["repro", "--task", task, "--config", str(config), "--data", str(self.dir),
                    "--out", str(self.dir / "out"), "--device", "cpu"]
            with mock.patch("sys.argv", argv), mock.patch.object(repro, "check_budget"), \
                    mock.patch.object(repro, "run_grid") as run_grid:
                with self.assertRaisesRegex(ValueError, "toy/1/rot"):
                    repro.main()
                run_grid.assert_not_called()


class ReferenceFileTest(unittest.TestCase):
    def test_the_saved_reference_covers_all_twenty_splits(self):
        saved = json.loads(Path(CFG["splits"]["path"]).read_text(encoding="utf-8"))["splits"]
        self.assertEqual(set(saved), {f"{d}/{s}/{c}" for d in CFG["datasets"] for s in CFG["seeds"]
                                      for c in CFG["conditions"]})
        self.assertEqual(len(saved), 20)


if __name__ == "__main__":
    unittest.main()
