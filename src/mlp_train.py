"""MLP의 전처리와 학습 루프. 인터페이스는 src/tune.py의 fit_predict와 같다."""
import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import QuantileTransformer
from torch import nn

from src.mlp import MLP


def preprocess(X_train, X_test):
    """(학습 배열, 테스트 배열), float32. 통계는 X_train으로만 fit한다.

    수치 열: 중앙값 대체 후 정규분위수 변환(Grinsztajn et al.의 신경망 전처리). category 열: one-hot.
    """
    cats = [c for c in X_train.columns if isinstance(X_train[c].dtype, pd.CategoricalDtype)]
    nums = [c for c in X_train.columns if c not in cats]
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    scaler = QuantileTransformer(output_distribution="normal",
                                 n_quantiles=min(1000, len(X_train)), subsample=None)
    scaler.fit(imputer.fit_transform(X_train[nums]))

    def apply(X):
        parts = [scaler.transform(imputer.transform(X[nums]))]
        if cats:
            parts.append(pd.get_dummies(X[cats]).to_numpy())
        return np.hstack(parts).astype(np.float32)

    return apply(X_train), apply(X_test)


def mlp_fit_predict(X_train, y_train, X_test, params, seed, model_cls=MLP, device="cpu"):
    torch.manual_seed(seed)  # 가중치 초기화, 배치 순서, dropout이 전부 이 시드를 따라가
    train, test = preprocess(X_train, X_test)
    y = np.asarray(y_train, dtype=np.float32)
    mean, std = float(y.mean()), float(y.std()) or 1.0

    # from_numpy는 numpy 메모리를 그대로 텐서로 감싸고, .to(device)는 그 텐서를 CPU/GPU로 옮겨
    x = torch.from_numpy(train).to(device)
    target = torch.from_numpy((y - mean) / std).to(device)
    model = model_cls(train.shape[1], params["hidden_dim"], params["n_layers"],
                      params["dropout"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=params["lr"],
                                  weight_decay=params["weight_decay"])
    loss_fn = nn.MSELoss()

    model.train()  # 학습 모드: dropout이 켜져
    for _ in range(params["epochs"]):
        for batch in torch.randperm(len(x)).split(params["batch_size"]):  # 섞은 행 번호를 배치 크기로 자름
            out = model(x[batch])
            if out.shape != target[batch].shape:  # (B,1)이면 MSELoss가 조용히 (B,B)로 브로드캐스트해
                raise ValueError(f"MLP 출력 shape {tuple(out.shape)}, 필요한 것은 (B,)")
            optimizer.zero_grad()  # PyTorch는 grad를 누적하니까 매번 비워야 해
            loss_fn(out, target[batch]).backward()
            optimizer.step()

    model.eval()  # 평가 모드: dropout이 꺼져
    with torch.no_grad():  # 이 블록에서는 grad 계산 기록을 안 남겨
        pred = model(torch.from_numpy(test).to(device))
    return pred.cpu().numpy() * std + mean  # .numpy()는 CPU 텐서만 되니까 .cpu() 먼저
