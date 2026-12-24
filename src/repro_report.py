"""재현 확장(결정 0002)의 집계. python -m src.repro_report

test accuracy를 여기서만 읽는다. 설정과 트리 쪽은 validation accuracy로만 고른다.
"""
import argparse
from pathlib import Path

import pandas as pd

from src.repro import KEY, NEURAL, TREES, load_config, read_rows

FT = "FT-Transformer"
CELL = KEY[:-1]
MISSING = "미실행"


def select(rows, cfg):
    """칸(데이터, 시드, 조건, 모델)마다 validation accuracy가 가장 높은 1행. 탐색이 덜 끝난 칸은 뺀다."""
    if rows.duplicated(KEY).any():
        raise ValueError("같은 실행이 두 번 저장돼 있다")
    complete = rows[rows.groupby(CELL)["trial"].transform("size") == cfg["n_iter"]]
    scored = complete.dropna(subset=["val_accuracy"])
    order = scored.sort_values(["val_accuracy", "trial"], ascending=[False, True])
    return order.drop_duplicates(CELL).sort_values(CELL).reset_index(drop=True)


def accuracy_table(best, cfg):
    """데이터셋별 test accuracy(시드 평균)와 차이. 시드 하나라도 없으면 NaN."""
    val, test = (best.set_index(CELL)[c].unstack("model").reindex(columns=TREES + NEURAL)
                 for c in ("val_accuracy", "test_accuracy"))
    hist, forest = TREES
    tree = test[hist].where(val[hist] >= val[forest], test[forest])
    test["트리"] = tree.where(val[TREES].notna().all(axis=1))
    out = pd.DataFrame(index=pd.Index(cfg["datasets"], name="dataset"))
    for condition in cfg["conditions"]:
        for model in test.columns:
            cell = test[model].unstack("seed").reindex(
                pd.MultiIndex.from_product([cfg["datasets"], [condition]]), columns=cfg["seeds"])
            out[f"{model}_{condition}"] = cell.mean(axis=1, skipna=False).to_numpy()
    for condition in cfg["conditions"]:
        out[f"트리-FT_{condition}"] = out[f"트리_{condition}"] - out[f"{FT}_{condition}"]
    for model in ("트리", FT, "MLP"):
        out[f"하락_{model}"] = out[f"{model}_base"] - out[f"{model}_rot"]
    return out


def verdicts(table):
    """성공 기준 1(기본), 2(회전). 5개 중 하나라도 미실행이면 판정하지 않는다."""
    def judge(diff, wins, text):
        if diff.isna().any():
            return "판정하지 않음 (미실행 있음)"
        diff = diff.round(9)  # 소수 계산 오차로 0이 음수가 되는 것을 막는다
        return text if wins(diff).sum() >= 4 and diff.mean().round(9) > 0 else "재현하지 못함"

    return {"기본": judge(table["트리-FT_base"], lambda d: d >= 0, "트리 우위 방향 재현"),
            "회전": judge(table["하락_트리"] - table[f"하락_{FT}"], lambda d: d > 0, "트리가 회전에 더 약한 방향 재현")}


def epoch_table(rows, max_epochs):
    """신경망 전체 실행(고른 설정만이 아니라)에서 최대 epoch에 닿은 비율."""
    nn = rows[rows["model"].isin(NEURAL)]
    nn = nn.assign(hit=nn["stopped_epoch"] >= max_epochs)
    return nn.groupby(["model", "condition"]).agg(
        runs=("hit", "size"), hit_max_epochs=("hit", "sum"), hit_max_share=("hit", "mean"),
        median_stopped_epoch=("stopped_epoch", "median"), median_best_epoch=("best_epoch", "median")).reset_index()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/repro.yaml")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    cfg, out = load_config(args.config), Path(args.out)
    found = [r for r in (read_rows(out / f"repro_runs_{k}.csv") for k in ("trees", "nn")) if len(r)]
    if not found:
        parser.error(f"{out}에 실행 결과가 없다")
    rows = pd.concat(found, ignore_index=True)

    table = accuracy_table(select(rows, cfg), cfg)
    table.to_csv(out / "repro_accuracy.csv", encoding="utf-8", lineterminator="\n", na_rep=MISSING)
    print(table.T.round(4).to_string(na_rep=MISSING))
    if rows["model"].isin(NEURAL).any():
        epochs = epoch_table(rows, cfg["training"]["max_epochs"])
        epochs.to_csv(out / "repro_epochs.csv", index=False, encoding="utf-8", lineterminator="\n")
        print("\n" + epochs.to_string(index=False))
    result = pd.Series(verdicts(table), name="verdict").rename_axis("criterion").reset_index()
    result.to_csv(out / "repro_verdict.csv", index=False, encoding="utf-8", lineterminator="\n")
    print("\n" + result.to_string(index=False))


if __name__ == "__main__":
    main()
