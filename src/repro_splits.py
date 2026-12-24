"""재현 확장의 데이터 분할과, 그 분할이 PC와 Colab에서 같은지 확인하는 코드.

분할마다 라벨은 sha256으로, 입력은 행마다 고정 난수를 곱해 더한 값(feature마다 숫자 하나)으로 남긴다.
행 순서가 바뀌거나 값 하나가 달라져도 합이 달라지고, 운영체제에 따른 반올림 차이는 허용 오차에 든다.
"""
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn

from reference.repro_small import NTE, NTR, NVAL, load, transform


def load_split(data_dir, dataset, seed, condition):
    """{"train"|"val"|"test": (X, y)}. 분할, 정규분위수 변환, 회전은 reference/repro_small.py 그대로."""
    X, y = load(f"{data_dir}/{dataset}.csv", seed)
    if [len(a) for a in X] != [NTR, NVAL, NTE]:
        raise ValueError(f"{dataset}: 행이 모자란다 {[len(a) for a in X]}")
    X, y = transform((condition, 0), X, y, np.random.RandomState(1000 + seed))
    return dict(zip(("train", "val", "test"), zip(X, y)))


def versions():
    return {"python": platform.python_version(), "platform": platform.system(), "numpy": np.__version__,
            "scipy": scipy.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__}


def fingerprint(split):
    out = {}
    for part, (X, y) in split.items():
        weight = np.random.RandomState(0).normal(size=len(X)) / len(X) ** 0.5
        out[part] = {"y": hashlib.sha256(np.asarray(y, dtype=np.uint8).tobytes()).hexdigest(),
                     "x": (weight @ X).tolist()}
    return out


def difference(expected, actual, tolerance):
    """처음 찾은 차이를 설명하는 문자열. 같으면 None."""
    for part, want in expected.items():
        got = actual[part]
        if got["y"] != want["y"]:
            return f"{part} 라벨이 다르다"
        if len(got["x"]) != len(want["x"]):
            return f"{part} 입력의 feature 수가 다르다 ({len(want['x'])} -> {len(got['x'])})"
        gap = float(np.abs(np.subtract(got["x"], want["x"])).max())
        if not gap <= tolerance:  # NaN도 여기서 걸린다
            return f"{part} 입력이 다르다 (최대 차이 {gap:.3g}, 허용 {tolerance:.3g})"
    return None


def all_fingerprints(cfg, data_dir):
    return {f"{d}/{s}/{c}": fingerprint(load_split(data_dir, d, s, c))
            for d in cfg["datasets"] for s in cfg["seeds"] for c in cfg["conditions"]}


def write_splits(cfg, data_dir):
    path = Path(cfg["splits"]["path"])
    saved = {"versions": versions(), "splits": all_fingerprints(cfg, data_dir)}
    path.write_text(json.dumps(saved, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"{path}: 분할 {len(saved['splits'])}개 저장", flush=True)


def check_splits(cfg, data_dir):
    """확인한 분할 수를 돌려준다. 기준값이 없거나 하나라도 다르면 ValueError."""
    path = Path(cfg["splits"]["path"])
    if not path.exists():
        raise ValueError(f"기준값 {path}이 없다")
    saved = json.loads(path.read_text(encoding="utf-8"))
    actual = all_fingerprints(cfg, data_dir)
    if set(saved["splits"]) != set(actual):
        raise ValueError(f"기준값의 분할 {len(saved['splits'])}개와 설정의 분할 {len(actual)}개가 다르다")
    bad = {k: d for k in actual if (d := difference(saved["splits"][k], actual[k], cfg["splits"]["tolerance"]))}
    if bad:
        lines = "\n".join(f"  {k}: {d}" for k, d in bad.items())
        raise ValueError(f"분할 {len(actual)}개 중 {len(bad)}개가 기준값과 다르다. 본 실행을 하지 않는다\n{lines}\n"
                         f"기준값 버전 {saved['versions']}\n지금 버전 {versions()}")
    print(f"분할 {len(actual)}개가 기준값과 같다", flush=True)
    return len(actual)
