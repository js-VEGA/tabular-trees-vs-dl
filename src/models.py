"""트리 모델의 fit_predict. 인터페이스는 src/tune.py 참고. MLP는 src/mlp_train.py."""
import lightgbm as lgb
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer


def lgbm_fit_predict(X_train, y_train, X_test, params, seed):
    """결측과 category 열은 LightGBM이 직접 처리한다."""
    model = lgb.LGBMRegressor(random_state=seed, deterministic=True, force_row_wise=True,
                              subsample_freq=1, verbose=-1, **params)
    return model.fit(X_train, y_train).predict(X_test)


def _codes(X):
    """category 열을 정수 코드로. 범주 목록은 패널 전체에서 정해져 fold마다 같다."""
    return X.assign(**{c: X[c].cat.codes for c in X.columns
                       if isinstance(X[c].dtype, pd.CategoricalDtype)})


def rf_fit_predict(X_train, y_train, X_test, params, seed):
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    model = RandomForestRegressor(random_state=seed, n_jobs=-1, **params)
    model.fit(imputer.fit_transform(_codes(X_train)), y_train)
    model.n_jobs = 1  # 병렬 예측은 합산 순서가 달라져 마지막 자리가 흔들린다
    return model.predict(imputer.transform(_codes(X_test)))
