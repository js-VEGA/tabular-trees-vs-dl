"""python -m src.run --config configs/main.yaml : results/*.csv를 다시 만든다.

--task leak2x2 : LightGBM 누수 2x2 (결정 기록 0001 규칙 4)        -> results/leak2x2_*.csv
--task compare : 세 모델 비교 (0001 규칙 1~3, 5)                  -> results/compare_*.csv
--task all     : 둘 다 (기본)

compare가 0001에서 정하지 않은 부분을 어떻게 읽었는지 (결과를 보기 전에 정함):
- 시간 평가: feature 58, 매월 재학습, 테스트 원점 6개(534행). 2x2의 "기준 결과" 칸과 같은 분할이다.
- 지역 평가: feature 58, 패널 전체 행을 지역 GroupKFold 5-fold로 나눠 각 행을 한 번씩 테스트에 쓴다.
  학습과 테스트가 같은 달을 공유하므로 "처음 보는 지역" 성능이다.
- 모델 간 차이 방향: MLP-LightGBM, MLP-RandomForest, RandomForest-LightGBM. baseline은 "모델 - baseline".
results/에는 집계값만 쓴다. 행 단위 예측은 지역명과 실제값이 드러나므로 저장하지 않는다.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed

from src.baseline import train_mean, zero_growth
from src.bootstrap import paired_region_bootstrap, seed_mean_abs_error
from src.data import load_config, load_panel
from src.mlp_train import mlp_fit_predict
from src.models import lgbm_fit_predict, rf_fit_predict
from src.splits import leaky_split, region_group_splits, rolling_origin_splits
from src.tune import random_search

BASELINES = {"zero_growth": zero_growth, "train_mean": train_mean}


def verdict(lo, hi):
    return "차이를 확인하지 못함" if lo <= 0 <= hi else "차이 있음"


def lgbm_single_thread(X_train, y_train, X_test, params, seed):
    """작업 단위로 병렬화하므로 LightGBM은 스레드 하나만 쓴다."""
    return lgbm_fit_predict(X_train, y_train, X_test, {**params, "n_jobs": 1}, seed)


def mlp_single_thread(X_train, y_train, X_test, params, seed):
    """작업 단위로 병렬화하므로 torch도 스레드 하나만 쓴다 (같은 시드면 결과도 같다)."""
    torch.set_num_threads(1)
    return mlp_fit_predict(X_train, y_train, X_test, params, seed)


def tune_and_predict(df, feats, train, test, cfg, fit_predict, seed, space_key="lightgbm"):
    """학습 행 안에서 고른 params로 학습 행 전체를 다시 학습해 테스트 행을 예측한다."""
    X, y = df[feats], df["g12"].to_numpy()
    params, history = random_search(
        X.iloc[train], y[train], df[cfg["data"]["region_col"]].iloc[train], fit_predict,
        cfg["tuning"]["space"][space_key], cfg["tuning"]["n_iter"], cfg["split"]["group_folds"], seed)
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


# 이름: (탐색 공간 이름, fit_predict, 작업 단위 병렬화 여부)
# RandomForest는 학습 안에서 스레드를 쓰므로 작업은 하나씩 돌린다 (둘 다 병렬이면 스레드가 넘친다).
MODELS = {
    "LightGBM": ("lightgbm", lgbm_single_thread, True),
    "RandomForest": ("random_forest", rf_fit_predict, False),
    "MLP": ("mlp", mlp_single_thread, True),
}
MODEL_CONTRASTS = [("MLP", "LightGBM"), ("MLP", "RandomForest"), ("RandomForest", "LightGBM")]


def run_compare(df, feats, cfg, models=MODELS, n_jobs=1):
    """세 모델 비교. (MAE 표, 차이와 신뢰구간 표, 탐색 기록 표). 지역 평가와 시간 평가를 따로 낸다."""
    month, region = cfg["data"]["month_col"], cfg["data"]["region_col"]
    sp, seeds = cfg["split"], cfg["seeds"]
    evals = {
        "time": list(rolling_origin_splits(df, month, sp["test_origins"], sp["horizon"])),
        "region": [(k, tr, te) for k, (tr, te) in enumerate(region_group_splits(df, region, sp["group_folds"]))],
    }
    test_rows = {}
    for ev, parts in evals.items():
        rows = np.concatenate([te for _, _, te in parts])
        if len(np.unique(rows)) != len(rows):
            raise ValueError(f"{ev} 평가에서 같은 행이 테스트에 두 번 들어갔다")
        test_rows[ev] = np.sort(rows)

    y = df["g12"].to_numpy()
    err, search = {}, []
    for name, (space_key, fit_predict, parallel) in models.items():
        tasks = [(ev, origin, train, test, seed)
                 for ev, parts in evals.items() for origin, train, test in parts for seed in seeds]
        done = Parallel(n_jobs=n_jobs if parallel else 1, verbose=5 if parallel and n_jobs != 1 else 0)(
            delayed(tune_and_predict)(df, feats, train, test, cfg, fit_predict, seed, space_key)
            for _, _, train, test, seed in tasks)
        preds = {ev: np.full((len(seeds), len(df)), np.nan) for ev in evals}
        for (ev, origin, train, test, seed), (pred, params, cv_mae) in zip(tasks, done):
            preds[ev][seeds.index(seed), test] = pred
            search.append({"evaluation": ev, "model": name, "origin": origin, "seed": seed,
                           "n_train": len(train), "cv_mae": cv_mae, "params": json.dumps(params)})
        for ev in evals:
            err[name, ev] = seed_mean_abs_error(y[test_rows[ev]], preds[ev][:, test_rows[ev]])
        print(f"[{name}] 완료", flush=True)

    for bname, baseline in BASELINES.items():
        for ev, parts in evals.items():
            pred = np.full(len(df), np.nan)
            for _, train, test in parts:
                pred[test] = baseline(y[train], len(test))
            err[bname, ev] = np.abs(pred[test_rows[ev]] - y[test_rows[ev]])

    rows = []
    for (name, ev), e in err.items():
        sizes = [len(train) for _, train, _ in evals[ev]]
        rows.append({"model": name, "evaluation": ev, "mae": float(e.mean()), "n_test": len(e),
                     "n_train_min": min(sizes), "n_train_max": max(sizes)})

    diffs = []
    for ev in evals:
        regions = df[region].to_numpy()[test_rows[ev]]
        pairs = [(f"{a}-{b}", (a, ev), (b, ev)) for a, b in MODEL_CONTRASTS if a in models and b in models]
        pairs += [(f"{m}-{b}", (m, ev), (b, ev)) for m in models for b in BASELINES]
        for label, left, right in pairs:
            diff, lo, hi = paired_region_bootstrap(regions, err[left], err[right], cfg["bootstrap"]["n_resamples"])
            diffs.append({"evaluation": ev, "contrast": label, "diff": diff, "ci_low": lo, "ci_high": hi,
                          "verdict": verdict(lo, hi)})
    return pd.DataFrame(rows), pd.DataFrame(diffs), pd.DataFrame(search)


def save_tables(out, prefix, tables):
    out.mkdir(exist_ok=True)
    for name, table in tables:
        table.to_csv(out / f"{prefix}_{name}.csv", index=False, encoding="utf-8", lineterminator="\n")
        print(table.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/main.yaml")
    parser.add_argument("--out", default="results")
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument("--task", choices=["leak2x2", "compare", "all"], default="all")
    args = parser.parse_args()

    cfg = load_config(args.config)
    df, full, clean = load_panel(cfg)
    out = Path(args.out)
    if args.task in ("leak2x2", "all"):
        mae, diffs, search = run_leak2x2(df, full, clean, cfg, n_jobs=args.jobs)
        save_tables(out, "leak2x2", [("mae", mae), ("diff", diffs), ("search", search)])
    if args.task in ("compare", "all"):
        mae, diffs, search = run_compare(df, clean, cfg, n_jobs=args.jobs)
        save_tables(out, "compare", [("mae", mae), ("diff", diffs), ("search", search)])


if __name__ == "__main__":
    main()
