"""지역 단위 짝지은 부트스트랩 (결정 기록 0001 규칙 2)."""
import numpy as np


def seed_mean_abs_error(y_true, preds):
    """preds는 (시드, 행). 시드별 절대오차를 행마다 평균한다."""
    return np.abs(np.asarray(preds) - np.asarray(y_true)).mean(axis=0)


def paired_region_bootstrap(regions, err_a, err_b, n_resamples=10000, seed=0, level=0.95):
    """(MAE_a - MAE_b, 신뢰구간 하한, 상한). 지역을 복원추출하고 뽑힌 지역의 모든 행을 쓴다."""
    regions, err_a, err_b = np.asarray(regions), np.asarray(err_a), np.asarray(err_b)
    if not (len(regions) == len(err_a) == len(err_b)):
        raise ValueError("regions, err_a, err_b 길이가 다르다")
    delta = err_a - err_b
    _, code = np.unique(regions, return_inverse=True)
    total, count = np.bincount(code, weights=delta), np.bincount(code)

    pick = np.random.default_rng(seed).integers(len(count), size=(n_resamples, len(count)))
    diffs = total[pick].sum(axis=1) / count[pick].sum(axis=1)
    lo, hi = np.quantile(diffs, [(1 - level) / 2, (1 + level) / 2])
    return float(delta.mean()), float(lo), float(hi)
