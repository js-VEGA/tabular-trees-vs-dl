"""random search. 넘겨받은 학습 데이터 안의 지역 GroupKFold로만 고른다.

모델 인터페이스: fit_predict(X_train, y_train, X_test, params, seed) -> (len(X_test),) 배열.
결측 대체·스케일링은 fit_predict 안에서 X_train으로만 fit한다.
"""
import numpy as np
from sklearn.model_selection import GroupKFold


def sample_params(space, rng):
    out = {}
    for name, spec in space.items():
        (kind, arg), = spec.items()
        if kind == "choice":
            out[name] = arg[rng.integers(len(arg))]
        elif kind == "uniform":
            out[name] = float(rng.uniform(*arg))
        elif kind == "loguniform":
            out[name] = float(np.exp(rng.uniform(*np.log(arg))))
        elif kind == "int":              # 양 끝 포함
            out[name] = int(rng.integers(arg[0], arg[1] + 1))
        elif kind == "int_step":         # 균등 정수를 뽑아 step의 배수로 내림
            out[name] = int(rng.integers(arg[0], arg[1] + 1)) // arg[2] * arg[2]
        elif kind == "int_loguniform":
            out[name] = int(np.rint(np.exp(rng.uniform(*np.log(arg)))))
        elif kind == "int_normal":       # [평균, 표준편차]
            out[name] = int(np.rint(rng.normal(*arg)))
        elif kind == "lognormal":        # [중앙값, 로그 표준편차의 exp]
            out[name] = float(np.exp(rng.normal(*np.log(arg))))
        elif kind == "weighted":
            out[name] = arg["values"][rng.choice(len(arg["values"]), p=arg["p"])]
        else:
            raise ValueError(f"모르는 분포: {kind}")
    return out


def random_search(X, y, groups, fit_predict, space, n_iter, n_splits, seed):
    """(MAE가 가장 낮은 params, 전체 기록). MAE는 모든 검증 fold 행을 합쳐 계산한다."""
    y, groups = np.asarray(y, dtype=float), np.asarray(groups)
    folds = list(GroupKFold(n_splits=n_splits).split(X, groups=groups))
    rng = np.random.default_rng(seed)
    history = []
    for _ in range(n_iter):
        params = sample_params(space, rng)
        oof = np.empty(len(y))
        for tr, va in folds:
            oof[va] = fit_predict(X.iloc[tr], y[tr], X.iloc[va], params, seed)
        history.append({"params": params, "mae": float(np.abs(oof - y).mean())})
    return min(history, key=lambda h: h["mae"])["params"], history
