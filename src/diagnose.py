"""python -m src.diagnose : compare 결과를 본 뒤 추가한 진단 (결정 기록 0002). 0001의 판정은 바꾸지 않는다.

- 지역 평가에 baseline "같은 달 평균": 학습 fold 지역들의 같은 달 g12 평균
- 시간 평가의 테스트 원점별 Spearman 상관 (지역 89개의 순위), 시드별로 구해 평균
- 지역 평가의 원점 월별 Spearman 상관. 같은 달 안에서도 지역마다 예측한 fold 모델이 다르다.
results/compare_search.csv의 선택된 params로 다시 학습하므로 탐색은 하지 않는다.
results/diag_*.csv에는 집계값만 쓴다.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.bootstrap import paired_region_bootstrap, seed_mean_abs_error
from src.data import load_config, load_panel
from src.run import MODELS, save_tables, verdict
from src.splits import region_group_splits, rolling_origin_splits


def same_month_mean(months, y, train, test):
    """테스트 행마다 학습 행 중 같은 달의 타깃 평균."""
    means = pd.Series(y[train]).groupby(months[train]).mean()
    pred = means.reindex(months[test]).to_numpy()
    if np.isnan(pred).any():
        raise ValueError("학습 행에 없는 달이 테스트에 있다")
    return pred


def refit(df, feats, cfg, search, evaluation, parts):
    """(모델 -> (시드, 행) 예측)."""
    y, preds = df["g12"].to_numpy(), {}
    for name, (_, fit_predict, _) in MODELS.items():
        P = np.full((len(cfg["seeds"]), len(df)), np.nan)
        for origin, train, test in parts:
            for i, seed in enumerate(cfg["seeds"]):
                row = search[(search.evaluation == evaluation) & (search.model == name)
                             & (search.origin == origin) & (search.seed == seed)]
                P[i, test] = fit_predict(df[feats].iloc[train], y[train], df[feats].iloc[test],
                                         json.loads(row.params.item()), seed)
        preds[name] = P
    return preds


def spearman_by_month(months, y, preds, test):
    """test 행을 월별로 묶어 (월, 모델)마다 시드별 Spearman 상관의 평균."""
    out = []
    for month in np.unique(months[test]):
        rows = test[months[test] == month]
        for name, P in preds.items():
            rho = [pd.Series(p[rows]).corr(pd.Series(y[rows]), method="spearman") for p in P]
            out.append({"origin": int(month), "model": name, "spearman": float(np.mean(rho)),
                        "seed_min": float(np.min(rho)), "seed_max": float(np.max(rho)), "n": len(rows)})
    return pd.DataFrame(out)


def main():
    cfg = load_config("configs/main.yaml")
    df, _, feats = load_panel(cfg)
    sp, d = cfg["split"], cfg["data"]
    y, months = df["g12"].to_numpy(), df[d["month_col"]].to_numpy()
    search = pd.read_csv("results/compare_search.csv")
    saved = pd.read_csv("results/compare_mae.csv").set_index(["model", "evaluation"]).mae
    evals = {
        "time": list(rolling_origin_splits(df, d["month_col"], sp["test_origins"], sp["horizon"])),
        "region": [(k, tr, te) for k, (tr, te) in enumerate(region_group_splits(df, d["region_col"], sp["group_folds"]))],
    }
    preds = {ev: refit(df, feats, cfg, search, ev, parts) for ev, parts in evals.items()}
    rows = {ev: np.sort(np.concatenate([te for _, _, te in parts])) for ev, parts in evals.items()}
    for ev in evals:
        for name, P in preds[ev].items():
            mae = seed_mean_abs_error(y[rows[ev]], P[:, rows[ev]]).mean()
            if not np.isclose(mae, saved[name, ev], rtol=0, atol=1e-10):
                raise ValueError(f"{name} {ev}: 다시 학습한 MAE {mae}가 저장값 {saved[name, ev]}과 다르다")

    base = np.full(len(df), np.nan)
    for _, train, test in evals["region"]:
        base[test] = same_month_mean(months, y, train, test)
    base_err = np.abs(base - y)[rows["region"]]
    regions = df[d["region_col"]].to_numpy()[rows["region"]]
    contrasts = [{"contrast": "same_month_mean", "mae": float(base_err.mean())}]
    for name, P in preds["region"].items():
        err = seed_mean_abs_error(y[rows["region"]], P[:, rows["region"]])
        diff, lo, hi = paired_region_bootstrap(regions, err, base_err, cfg["bootstrap"]["n_resamples"])
        contrasts.append({"contrast": f"{name}-same_month_mean", "mae": float(err.mean()),
                          "diff": diff, "ci_low": lo, "ci_high": hi, "verdict": verdict(lo, hi)})

    save_tables(Path("results"), "diag", [("region_baseline", pd.DataFrame(contrasts)),
                                          ("spearman", spearman_by_month(months, y, preds["time"], rows["time"])),
                                          ("spearman_region", spearman_by_month(months, y, preds["region"], rows["region"]))])


if __name__ == "__main__":
    main()
