"""패널 로딩, g12 타깃 계산, feature 목록."""
import numpy as np
import pandas as pd
import yaml


def load_config(path="configs/main.yaml"):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def add_growth(df, cfg):
    """g12 = 다음 12개월 합 / 직전 12개월 합 - 1. persist12 = 직전 12개월의 성장률."""
    r, m, y = cfg["region_col"], cfg["month_col"], cfg["level_col"]
    lvl = df.pivot(index=m, columns=r, values=y).sort_index()
    idx = lvl.index.to_numpy()
    serial = (idx // 100) * 12 + idx % 100
    if np.any(np.diff(serial) != 1):
        raise ValueError("월이 연속이 아니다. rolling 합이 틀어진다.")

    bwd = lvl.rolling(12).sum()        # t-11 .. t
    fwd = bwd.shift(-12)               # t+1 .. t+12
    wide = {"base12_bwd": bwd, "base12_fwd": fwd,
            "g12": fwd / bwd - 1, "persist12": bwd / bwd.shift(12) - 1}

    out = df.copy()
    keys = pd.MultiIndex.from_arrays([out[m], out[r]])
    for name, table in wide.items():
        out[name] = table.stack(future_stack=True).reindex(keys).to_numpy()
    return out


def feature_columns(df, cfg, categorical, include_leaky):
    drop = set(cfg["drop_exact"])
    prefix = tuple(cfg["drop_prefix"])
    feats = [c for c in df.columns
             if c not in drop and not c.startswith(prefix)
             and (c in categorical or pd.api.types.is_numeric_dtype(df[c]))]
    unknown = [c for c in cfg["leaky"] if c not in feats]
    if unknown:
        raise ValueError(f"leaky 목록에 없는 열 이름: {unknown}")
    if include_leaky:
        return feats
    return [c for c in feats if c not in set(cfg["leaky"])]


def load_panel(config):
    """g12가 정의되는 행만 돌려준다. (df, 전체 feature, 누수 제거 feature)"""
    d = config["data"]
    df = pd.read_csv(d["path"]).sort_values([d["region_col"], d["month_col"]])
    df = add_growth(df.reset_index(drop=True), d)
    for c in d["categorical"]:
        df[c] = df[c].astype("category")

    fc = config["features"]
    full = feature_columns(df, fc, d["categorical"], include_leaky=True)
    clean = feature_columns(df, fc, d["categorical"], include_leaky=False)
    if (len(full), len(clean)) != (fc["n_all"], fc["n_clean"]):
        raise ValueError(f"feature 수가 설정과 다르다: {len(full)}, {len(clean)}")
    return df[df["g12"].notna()].reset_index(drop=True), full, clean
