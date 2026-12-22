"""분할. 돌려주는 값은 전부 df의 위치 인덱스(iloc용)."""
import numpy as np
from sklearn.model_selection import GroupKFold


def month_add(ym, k):
    y, m = divmod(int(ym), 100)
    total = y * 12 + (m - 1) + k
    return (total // 12) * 100 + total % 12 + 1


def assert_no_label_overlap(train_origins, test_origins, horizon):
    """학습 라벨(s+1..s+horizon)이 테스트 라벨(t+1..)과 겹치지 않는지 검사."""
    # python -O 에서도 꺼지지 않도록 assert 문 대신 직접 raise
    if len(train_origins) == 0 or len(test_origins) == 0:
        raise AssertionError("학습 또는 테스트가 비었다")
    last, first = max(train_origins), min(test_origins)
    if month_add(last, horizon) > first:
        raise AssertionError(f"라벨 겹침: 학습 원점 {last} + {horizon}개월 > 테스트 원점 {first}")


def rolling_origin_splits(df, month_col, test_origins, horizon):
    """테스트 월 t마다 (t, 원점 <= t-horizon 인 학습 행, 원점 == t 인 테스트 행)."""
    month = df[month_col].to_numpy()
    for t in test_origins:
        train = np.flatnonzero(month <= month_add(t, -horizon))
        test = np.flatnonzero(month == t)
        assert_no_label_overlap(month[train], month[test], horizon)
        yield t, train, test


def region_group_splits(df, region_col, n_splits):
    """지역 GroupKFold. 시간 간격은 없다 (처음 보는 지역 평가, 튜닝용)."""
    yield from GroupKFold(n_splits=n_splits).split(df, groups=df[region_col])


def leaky_split(df, month_col, train_max, test_origins):
    """기존 설계 재현용. 라벨이 겹친다. "누수 있음" 조건에서만 쓴다."""
    month = df[month_col].to_numpy()
    return (np.flatnonzero(month <= train_max),
            np.flatnonzero(np.isin(month, test_origins)))
