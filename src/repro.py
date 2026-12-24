"""재현 확장(결정 0002)의 실행. 실행 1회가 끝날 때마다 1행을 저장하고, 다시 시작하면 끝난 키를 건너뛴다.

python -m src.repro --task data                       공개 CSV 5개를 받아 sha256을 확인한다
python -m src.repro --task splits                     분할 20개가 PC 기준값(configs/repro_splits.json)과 같은지 확인한다
python -m src.repro --task time  --out <Drive 폴더>   T4에서 epoch 시간만 잰다 (accuracy는 계산하지 않음)
python -m src.repro --task nn    --out <Drive 폴더>   T4 본 실행. 시간 추정이 없거나 상한을 넘거나 분할이 다르면 거부한다
python -m src.repro --task trees                      CPU에서 HistGBT와 RandomForest. 분할이 다르면 거부한다
python -m src.repro_report                            집계
"""
import argparse
import csv
import hashlib
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

from src.ft_transformer import FTTransformer
from src.mlp import MLP
from src.nn_train import accuracy, fit
from src.repro_splits import check_splits, load_split, write_splits
from src.tune import sample_params

NEURAL, TREES = ["MLP", "FT-Transformer"], ["HistGBT", "RandomForest"]
KEY = ["dataset", "seed", "condition", "model", "trial"]
TIMING_KEY = ["dataset", "model", "params"]


def load_config(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def draw_configs(cfg, model, seed):
    """[기본값, 뽑은 설정 n_iter-1개]. 데이터셋과 조건에 상관없이 시드가 같으면 같다."""
    spec, rng = cfg["models"][model], np.random.default_rng(seed)
    drawn = [sample_params(spec["space"], rng) for _ in range(cfg["n_iter"] - 1)]
    # CPU나 운영체제가 다르면 마지막 비트가 달라질 수 있다. 12자리로 맞춰야 이어서 돌 때 같은 설정으로 본다
    return [spec["default"]] + [{k: float(f"{v:.12g}") if isinstance(v, float) else v for k, v in p.items()}
                                for p in drawn]


def to_json(params):
    return json.dumps(params, sort_keys=True)


# --- 데이터 ---

def download(cfg):
    folder = Path(cfg["data"]["dir"])
    folder.mkdir(parents=True, exist_ok=True)
    for name in cfg["datasets"]:
        path = folder / f"{name}.csv"
        if not path.exists():
            with urllib.request.urlopen(f"{cfg['data']['url']}/{name}.csv") as response:
                path.write_bytes(response.read())
        if hashlib.sha256(path.read_bytes()).hexdigest() != cfg["data"]["sha256"][name]:
            raise ValueError(f"{path}: sha256이 configs의 값과 다르다")
        print(f"{path} 확인", flush=True)


# --- 저장 ---

def read_rows(path):
    """저장된 행. 저장 도중 끊긴 마지막 줄은 파일에서 지우고 다시 실행하게 한다."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()
    raw = path.read_bytes()
    whole = raw[:raw.rfind(b"\n") + 1]
    if whole != raw:
        path.write_bytes(whole)
    return pd.read_csv(path) if whole else pd.DataFrame()


def append_row(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    columns = list(row) if new else list(pd.read_csv(path, nrows=0))
    if set(columns) != set(row):
        raise ValueError(f"{path}: 저장된 열과 새 행의 열이 다르다")
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, columns, lineterminator="\n")
        if new:
            writer.writeheader()
        writer.writerow(row)


# --- 모델 ---

def build_nn(model, n_features, params):
    p = params
    if model == "MLP":
        return MLP(n_features, p["width"], p["n_layers"], p["dropout"])
    return FTTransformer(n_features, p["d_token"], p["n_blocks"], p["n_heads"], p["ffn_factor"],
                         p["attention_dropout"], p["ffn_dropout"], p["residual_dropout"])


def build_tree(model, params, seed):
    if model == "HistGBT":
        return HistGradientBoostingClassifier(random_state=seed, **params)
    return RandomForestClassifier(random_state=seed, n_jobs=-1, **params)


def to_tensors(part, device):
    X, y = part
    return torch.tensor(X, dtype=torch.float32, device=device), torch.tensor(y, dtype=torch.float32, device=device)


def train_nn(cfg, model, params, train, val, seed, device, max_epochs):
    torch.manual_seed(seed)  # 가중치 초기화, 배치 순서, dropout이 전부 이 시드를 따라가
    x, y = to_tensors(train, device)
    net = build_nn(model, x.shape[1], params).to(device)
    t = cfg["training"]
    return net, fit(net, x, y, *to_tensors(val, device), params, max_epochs, t["patience"], t["scheduler"])


def device_name(device):
    return torch.cuda.get_device_name(device) if torch.device(device).type == "cuda" else str(device)


def run_nn(cfg, model, params, split, seed, device):
    start, limit = time.perf_counter(), cfg["training"]["max_epochs"]
    net, out = train_nn(cfg, model, params, split["train"], split["val"], seed, device, limit)
    # 발산한 실행은 원본처럼 점수를 비워 둔다. 설정 선택에서 자동으로 빠진다
    val, test = ((accuracy(net, *to_tensors(split[k], device)) for k in ("val", "test")) if out["best_epoch"]
                 else (float("nan"), float("nan")))
    return {"val_accuracy": val, "test_accuracy": test, "val_loss": out["val_loss"],
            "best_epoch": out["best_epoch"], "stopped_epoch": out["stopped_epoch"], "max_epochs": limit,
            "seconds": time.perf_counter() - start, "device": device_name(device)}


def run_tree(model, params, split, seed):
    start = time.perf_counter()
    fitted = build_tree(model, params, seed).fit(*split["train"])
    return {"val_accuracy": fitted.score(*split["val"]), "test_accuracy": fitted.score(*split["test"]),
            "seconds": time.perf_counter() - start, "device": "cpu"}


# --- 실행 ---

def run_grid(cfg, models, path, data_dir, runner, max_hours=float("inf")):
    """runner(model, params, split, seed) -> 결과 열. 상한은 파일에 저장된 실행 시간의 합으로 센다."""
    saved = read_rows(path)
    done = {tuple(r[k] for k in KEY): r["params"] for r in saved.to_dict("records")}
    used = float(saved["seconds"].sum()) if len(saved) else 0.0
    for dataset in cfg["datasets"]:
        for seed in cfg["seeds"]:
            for condition in cfg["conditions"]:
                split = None
                for model in models:
                    for trial, params in enumerate(draw_configs(cfg, model, seed)):
                        key = (dataset, seed, condition, model, trial)
                        if key in done:
                            if done[key] != to_json(params):
                                raise ValueError(f"{key}: 저장된 설정이 지금 설정과 다르다. 다른 --out을 써야 한다")
                            continue
                        if used >= max_hours * 3600:
                            print(f"시간 상한 {max_hours}시간을 다 썼다. 남은 실행은 미실행으로 둔다", flush=True)
                            return
                        split = split or load_split(data_dir, dataset, seed, condition)
                        result = runner(model, params, split, seed)
                        append_row(path, {**dict(zip(KEY, key)), **result, "params": to_json(params)})
                        used += result["seconds"]
                        print(*key, f"{result['seconds']:.1f}s", flush=True)


def timing_plan(cfg, models):
    """{(dataset, model, params): 본 실행에서 이 설정으로 도는 횟수}"""
    plan = {}
    for dataset in cfg["datasets"]:
        for model in models:
            for seed in cfg["seeds"]:
                for params in draw_configs(cfg, model, seed):
                    key = (dataset, model, to_json(params))
                    plan[key] = plan.get(key, 0) + len(cfg["conditions"])
    return plan


def time_grid(cfg, models, path, data_dir, device):
    saved = read_rows(path)
    done = {tuple(r[k] for k in TIMING_KEY) for r in saved.to_dict("records")}
    epochs, current, split = 1 + cfg["training"]["timing_epochs"], None, None
    for key, runs in timing_plan(cfg, models).items():
        dataset, model, params = key
        if key in done:
            continue
        if dataset != current:
            split = load_split(data_dir, dataset, cfg["seeds"][0], cfg["conditions"][0])
            del split["test"]  # 시간을 잴 때는 test를 쓰지 않는다
            current = dataset
        _, out = train_nn(cfg, model, json.loads(params), split["train"], split["val"], cfg["seeds"][0],
                          device, epochs)
        seconds = float(np.median(out["epoch_seconds"][1:]))  # 첫 epoch은 준비 시간이 섞여서 뺀다
        append_row(path, {"dataset": dataset, "model": model, "epoch_seconds": seconds, "runs": runs,
                          "val_loss": out["val_loss"], "epochs": epochs, "device": device_name(device),
                          "params": params})
        print(dataset, model, f"epoch {seconds:.3f}s", f"val_loss {out['val_loss']:.4f}", params, flush=True)


def estimate_hours(timing, max_epochs):
    """조기 중단 없이 모든 실행이 max_epochs까지 간다고 본 값."""
    return float((timing["epoch_seconds"] * timing["runs"]).sum() * max_epochs / 3600)


def check_budget(cfg, models, path, device):
    """추정 시간을 돌려준다. 다 재지 않았거나, 장치가 다르거나, 상한을 넘으면 ValueError."""
    timing, plan, limit = read_rows(path), timing_plan(cfg, models), cfg["training"]["max_hours"]
    seen = {tuple(r[k] for k in TIMING_KEY): r["runs"] for r in timing.to_dict("records")}
    if seen != plan:
        raise ValueError(f"시간 측정이 끝나지 않았다 ({len(seen)}/{len(plan)}). --task time을 먼저 돌린다")
    if set(timing["device"]) != {device}:
        raise ValueError(f"시간을 잰 장치 {set(timing['device'])}와 지금 장치 {device}가 다르다")
    hours = estimate_hours(timing, cfg["training"]["max_epochs"])
    if hours > limit:
        raise ValueError(f"추정 {hours:.1f}시간이 상한 {limit}시간을 넘는다. 본 실행을 하지 않고 다시 정한다")
    return hours


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["data", "splits", "splits-write", "time", "nn", "trees"], required=True)
    parser.add_argument("--config", default="configs/repro.yaml")
    parser.add_argument("--data", help="CSV 폴더 (기본: configs의 data.dir)")
    parser.add_argument("--out", default="results")
    parser.add_argument("--device", default="cuda", help="time과 nn이 쓰는 장치")
    args = parser.parse_args()

    cfg, out = load_config(args.config), Path(args.out)
    data_dir, timing = args.data or cfg["data"]["dir"], out / "repro_timing.csv"
    if args.task == "data":
        download(cfg)
    elif args.task == "splits":
        check_splits(cfg, data_dir)
    elif args.task == "splits-write":
        write_splits(cfg, data_dir)
    elif args.task == "trees":
        check_splits(cfg, data_dir)
        run_grid(cfg, TREES, out / "repro_runs_trees.csv", data_dir, run_tree)
    else:
        if args.device == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA 장치가 없다")
        if args.task == "time":
            time_grid(cfg, NEURAL, timing, data_dir, args.device)
            hours = estimate_hours(read_rows(timing), cfg["training"]["max_epochs"])
            print(f"추정 {hours:.1f}시간 (상한 {cfg['training']['max_hours']}시간, 조기 중단 없이 계산)")
        else:
            check_budget(cfg, NEURAL, timing, device_name(args.device))
            check_splits(cfg, data_dir)
            run_grid(cfg, NEURAL, out / "repro_runs_nn.csv", data_dir,
                     lambda model, params, split, seed: run_nn(cfg, model, params, split, seed, args.device),
                     max_hours=cfg["training"]["max_hours"])


if __name__ == "__main__":
    main()
