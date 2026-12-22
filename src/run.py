"""python -m src.run --config configs/main.yaml : results/*.csv를 다시 만든다.

지금 실행하는 것은 LightGBM 누수 2x2(결정 기록 0001 규칙 4)뿐이다.
results/에는 집계값만 쓴다. 행 단위 예측은 지역명과 실제값이 드러나므로 저장하지 않는다.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.baseline import train_mean, zero_growth
from src.bootstrap import paired_region_bootstrap, seed_mean_abs_error
from src.data import load_config, load_panel
from src.models import lgbm_fit_predict
from src.splits import leaky_split, rolling_origin_splits
from src.tune import random_search

BASELINES = {"zero_growth": zero_growth, "train_mean": train_mean}


def verdict(lo, hi):
    return "차이를 확인하지 못함" if lo <= 0 <= hi else "차이 있음"


def lgbm_single_thread(X_train, y_train, X_test, params, seed):
    """작업 단위로 병렬화하므로 LightGBM은 스레드 하나만 쓴다."""
    return lgbm_fit_predict(X_train, y_train, X_test, {**params, "n_jobs": 1}, seed)


def tune_and_predict(df, feats, train, test, cfg, fit_predict, seed):
    """학습 행 안에서 고른 params로 학습 행 전체를 다시 학습해 테스트 행을 예측한다."""
    X, y = df[feats], df["g12"].to_numpy()
    params, history = random_search(
        X.iloc[train], y[train], df[cfg["data"]["region_col"]].iloc[train], fit_predict,
        cfg["tuning"]["space"]["lightgbm"], cfg["tuning"]["n_iter"], cfg["split"]["group_folds"], seed)
    pred = fit_predict(X.iloc[train], y[train], X.iloc[test], params, seed)
    return pred, params, min(h["mae"] for h in history)


def run_leak2x2(df, full, clean, cfg, fit_predict=lgbm_single_thread, n_jobs=1):
    """(MAE 표, 차이와 신뢰구간 표, 탐색 기록 표)."""
    month, sp, seeds = cfg["data"]["month_col"], cfg["split"], cfg["seeds"]
    leaky_train, test_rows = leaky_split(df, month, sp["leaky_train_max"], sp["test_origins"])
    splits = {
        "leaky": [(sp["leaky_train_max"], leaky_train, test_rows)],
        "rolling": list(rolling_origin_splits(df, month, sp["test_origins"], sp["horizon"])),
    }
    rolling_test = np.sort(np.concatenate([te for _, _, te in splits["rolling"]]))
    if not np.array_equal(rolling_test, test_rows):
        raise ValueError("두 분할의 테스트 행이 다르다")

    tasks = [(split, feats, origin, train, test, seed)
             for split, parts in splits.items() for feats in (full, clean)
             for origin, train, test in parts for seed in seeds]
    done = Parallel(n_jobs=n_jobs, verbose=5 if n_jobs != 1 else 0)(
        delayed(tune_and_predict)(df, feats, train, test, cfg, fit_predict, seed)
        for _, feats, _, train, test, seed in tasks)

    y = df["g12"].to_numpy()
    preds, search = {}, []
    for (split, feats, origin, train, test, seed), (pred, params, cv_mae) in zip(tasks, done):
        cell = preds.setdefault((split, len(feats)), np.full((len(seeds), len(df)), np.nan))
        cell[seeds.index(seed), test] = pred
        search.append({"split": split, "features": len(feats), "origin": origin, "seed": seed,
                       "n_train": len(train), "cv_mae": cv_mae, "params": json.dumps(params)})

    err, rows = {}, []
    for (split, n_feat), pred in preds.items():
        err["LightGBM", split, n_feat] = seed_mean_abs_error(y[test_rows], pred[:, test_rows])
    for name, baseline in BASELINES.items():
        for split, parts in splits.items():
            pred = np.full(len(df), np.nan)
            for _, train, test in parts:
                pred[test] = baseline(y[train], len(test))
            err[name, split, 0] = np.abs(pred[test_rows] - y[test_rows])
    for (model, split, n_feat), e in err.items():
        sizes = [len(train) for _, train, _ in splits[split]]
        rows.append({"model": model, "split": split, "features": n_feat, "mae": float(e.mean()),
                     "n_test": len(e), "n_train_min": min(sizes), "n_train_max": max(sizes)})

    a, b = len(full), len(clean)
    pairs = [(f"feature_leak@{s}", ("LightGBM", s, a), ("LightGBM", s, b)) for s in splits]
    pairs += [(f"split@{n}", ("LightGBM", "leaky", n), ("LightGBM", "rolling", n)) for n in (a, b)]
    pairs += [(f"vs_{name}@{s},{n}", ("LightGBM", s, n), (name, s, 0))
              for name in BASELINES for s in splits for n in (a, b)]
    regions = df[cfg["data"]["region_col"]].to_numpy()[test_rows]
    diffs = []
    for label, left, right in pairs:
        diff, lo, hi = paired_region_bootstrap(regions, err[left], err[right],
                                               cfg["bootstrap"]["n_resamples"])
        diffs.append({"contrast": label, "diff": diff, "ci_low": lo, "ci_high": hi,
                      "verdict": verdict(lo, hi)})
    return pd.DataFrame(rows), pd.DataFrame(diffs), pd.DataFrame(search)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/main.yaml")
    parser.add_argument("--out", default="results")
    parser.add_argument("--jobs", type=int, default=-1)
    args = parser.parse_args()

    cfg = load_config(args.config)
    df, full, clean = load_panel(cfg)
    mae, diffs, search = run_leak2x2(df, full, clean, cfg, n_jobs=args.jobs)

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    for name, table in [("mae", mae), ("diff", diffs), ("search", search)]:
        table.to_csv(out / f"leak2x2_{name}.csv", index=False, encoding="utf-8", lineterminator="\n")
    print(mae.to_string(index=False))
    print(diffs.to_string(index=False))


if __name__ == "__main__":
    main()
