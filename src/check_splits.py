"""python -m src.check_splits : 실제 데이터의 분할 크기를 출력하고 검사한다."""
from src.data import load_config, load_panel
from src.splits import leaky_split, region_group_splits, rolling_origin_splits


def main():
    cfg = load_config()
    df, full, clean = load_panel(cfg)
    m, r, sp = cfg["data"]["month_col"], cfg["data"]["region_col"], cfg["split"]
    print(f"행 {len(df)}, 지역 {df[r].nunique()}, 원점 {df[m].min()}~{df[m].max()}")
    print(f"feature: 전체 {len(full)}, 누수 제거 {len(clean)}")

    print("\n[매월 재학습]")
    for t, tr, te in rolling_origin_splits(df, m, sp["test_origins"], sp["horizon"]):
        print(f"  t={t}: 학습 {len(tr)} (~{df[m].iloc[tr].max()}), 테스트 {len(te)}")

    print("\n[지역 GroupKFold]")
    for i, (tr, te) in enumerate(region_group_splits(df, r, sp["group_folds"]), 1):
        print(f"  fold {i}: 학습 {len(tr)}, 테스트 {len(te)} ({df[r].iloc[te].nunique()}개 지역)")

    tr, te = leaky_split(df, m, sp["leaky_train_max"], sp["test_origins"])
    print(f"\n[누수 있음] 학습 {len(tr)}, 테스트 {len(te)}")


if __name__ == "__main__":
    main()
