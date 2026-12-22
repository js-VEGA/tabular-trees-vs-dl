"""Small-scale reproduction of Grinsztajn et al. 2022 (sec. 5) with sklearn models.
Deviations from the paper (on purpose, to fit CPU/time): train<=4000 rows, 5 datasets, 2 seeds,
random search of 6 configs (first = defaults), sklearn MLP instead of Resnet/FT-Transformer,
raw test accuracy averaged over datasets (no ADTM normalisation).
Transformation logic mirrors LeoGrin/tabular-benchmark src/data_transforms.py.
usage: python repro_small.py DATA_DIR OUT_CSV
"""
import sys, warnings, itertools, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from joblib import Parallel, delayed
from scipy.spatial.distance import cdist
from scipy.stats import special_ortho_group
from sklearn.ensemble import HistGradientBoostingClassifier as HGB, RandomForestClassifier as RF
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import QuantileTransformer
NTR, NVAL, NTE, NITER = 4000, 1000, 3000, 6
DS = ["MagicTelescope", "credit", "california", "house_16H", "pol"]

def load(path, seed):
    df = pd.read_csv(path)
    y = pd.factorize(df.iloc[:, -1])[0]
    X = df.iloc[:, :-1].select_dtypes("number").values.astype(float)
    top = np.argsort(-np.bincount(y))[:2]; m = np.isin(y, top)
    X, y = X[m], (y[m] == top[0]).astype(int)
    rng = np.random.RandomState(seed)
    # balance classes like the paper, then subsample
    n1 = min(y.sum(), (1 - y).sum()); idx = np.r_[rng.choice(np.where(y == 1)[0], n1, False), rng.choice(np.where(y == 0)[0], n1, False)]
    rng.shuffle(idx); X, y = X[idx], y[idx]
    n = NTR + NVAL + NTE
    X, y = X[:n], y[:n]
    qt = QuantileTransformer(output_distribution="normal", n_quantiles=min(1000, NTR)).fit(X[:NTR])
    X = qt.transform(X)
    return (X[:NTR], X[NTR:NTR+NVAL], X[NTR+NVAL:]), (y[:NTR], y[NTR:NTR+NVAL], y[NTR+NVAL:])

def smooth_y(Xtr, ytr, cov_mult):
    C = np.cov(Xtr, rowvar=False) + 1e-6 * np.eye(Xtr.shape[1])
    L = np.linalg.cholesky(C); W = np.linalg.solve(L, Xtr.T).T
    d2 = cdist(W, W, "sqeuclidean") / cov_mult
    K = np.exp(-0.5 * (d2 - d2.min(1, keepdims=True)))  # stabilised per row
    return ((K @ ytr) / K.sum(1) > 0.5).astype(int)

def transform(cond, X, y, rng):
    (Xtr, Xv, Xte), (ytr, yv, yte) = X, y
    kind, p = cond
    if kind == "noise" and p > 0:
        k = int(round(p * Xtr.shape[1])); cols = rng.choice(Xtr.shape[1], k)
        mu, sd = Xtr.mean(0)[cols], ((np.quantile(Xtr, .75, 0) - np.quantile(Xtr, .25, 0)) / 1.349)[cols]
        add = lambda A: np.c_[A, rng.randn(A.shape[0], k) * sd + mu]
        Xtr, Xv, Xte = add(Xtr), add(Xv), add(Xte)
    elif kind in ("remove", "remove_rot") and p > 0:
        imp = RF(100, n_jobs=1, random_state=0).fit(Xtr, ytr).feature_importances_
        keep = np.argsort(-imp)[: Xtr.shape[1] - int(round(p * Xtr.shape[1]))]
        Xtr, Xv, Xte = Xtr[:, keep], Xv[:, keep], Xte[:, keep]
    if kind in ("rot", "remove_rot"):
        R = special_ortho_group.rvs(Xtr.shape[1], random_state=rng); Xtr, Xv, Xte = Xtr @ R, Xv @ R, Xte @ R
    if kind == "smooth" and p > 0:
        ytr = smooth_y(Xtr, ytr, p)
    return (Xtr, Xv, Xte), (ytr, yv, yte)

def configs(name, rng):
    out = [{}]
    for _ in range(NITER - 1):
        if name == "HistGBT": out.append(dict(learning_rate=10 ** rng.uniform(-2, -.3), max_leaf_nodes=int(rng.choice([8, 16, 31, 64])), min_samples_leaf=int(rng.choice([5, 20, 40]))))
        if name == "RandomForest": out.append(dict(max_features=float(rng.choice([.3, .5, .8, 1.0])), min_samples_leaf=int(rng.choice([1, 3, 5, 10]))))
        if name == "MLP": out.append(dict(hidden_layer_sizes=(int(rng.choice([64, 128, 256])),) * int(rng.choice([1, 2, 3])), alpha=10 ** rng.uniform(-6, -2), learning_rate_init=10 ** rng.uniform(-4, -2)))
    return out

def make(name, cfg, seed):
    if name == "HistGBT": return HGB(random_state=seed, **cfg)
    if name == "RandomForest": return RF(150, n_jobs=1, random_state=seed, **cfg)
    return MLPClassifier(early_stopping=True, max_iter=200, random_state=seed, **{"hidden_layer_sizes": (128, 128), **cfg})

def run(ds, seed, cond, data_dir):
    X, y = load(f"{data_dir}/{ds}.csv", seed)
    rng = np.random.RandomState(1000 + seed)
    X, y = transform(cond, X, y, rng)
    (Xtr, Xv, Xte), (ytr, yv, yte) = X, y
    rows = []
    for name in ["HistGBT", "RandomForest", "MLP"]:
        best = (-1, None)
        for cfg in configs(name, np.random.RandomState(seed)):
            m = make(name, cfg, seed).fit(Xtr, ytr); v = m.score(Xv, yv)
            if v > best[0]: best = (v, m.score(Xte, yte))
        rows.append(dict(dataset=ds, seed=seed, kind=cond[0], param=cond[1], model=name, val=best[0], test=best[1]))
    return rows

if __name__ == "__main__":
    data_dir, out = sys.argv[1], sys.argv[2]
    conds = [("base", 0)] + [("noise", p) for p in (.5, 1.0)] + [("remove", p) for p in (.25, .5)] + [("rot", 0), ("remove_rot", .5)] + [("smooth", p) for p in (.05, .25, 1.0)]
    tasks = list(itertools.product(DS, [0, 1], conds))
    res = Parallel(n_jobs=4, verbose=5)(delayed(run)(d, s, c, data_dir) for d, s, c in tasks)
    pd.DataFrame([r for rs in res for r in rs]).to_csv(out, index=False)
