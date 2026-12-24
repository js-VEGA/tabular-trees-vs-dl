"""재현 확장의 신경망 학습 루프 (이진 분류). 규칙은 결정 0002의 "신경망 학습 규칙".

test 데이터는 인자로 받지 않는다. 시간 측정과 본 실행이 같은 함수를 쓴다.
"""
import time

import torch
from torch.nn import functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau

STOP_THRESHOLD = 1e-4  # skorch EarlyStopping 기본값: 최저값보다 이 비율 넘게 낮아져야 개선


def fit(model, x, y, x_val, y_val, params, max_epochs, patience, scheduler):
    """model을 제자리에서 학습시키고 validation loss가 가장 낮았던 가중치로 되돌린다.

    best_epoch이 0이면 validation loss가 한 번도 유한하지 않았다는 뜻이다 (발산).
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    # ReduceLROnPlateau : 넘겨준 loss가 patience번 넘게 안 줄면 lr에 factor를 곱해
    plateau = ReduceLROnPlateau(optimizer, **scheduler) if params["lr_scheduler"] else None
    best_loss, best_epoch, best_state = float("inf"), 0, None
    stop_below, misses, epoch_seconds = float("inf"), 0, []

    for epoch in range(1, max_epochs + 1):
        start = time.perf_counter()
        model.train()
        total = torch.zeros((), device=x.device)
        for batch in torch.randperm(len(x), device=x.device).split(params["batch_size"]):
            out = model(x[batch])
            if out.shape != y[batch].shape:
                raise ValueError(f"모델 출력 shape {tuple(out.shape)}, 필요한 것은 (B,)")
            loss = F.binary_cross_entropy_with_logits(out, y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(batch)  # detach : grad 기록에서 떼어낸 값만 써

        model.eval()
        with torch.no_grad():
            # .item() : GPU 계산이 끝나길 기다렸다가 파이썬 숫자로 가져와. 그래서 아래 시간도 정확해
            val_loss = F.binary_cross_entropy_with_logits(model(x_val), y_val).item()
        if plateau:
            plateau.step(total.item() / len(x))  # 원본(skorch 기본값)처럼 train loss를 봐
        epoch_seconds.append(time.perf_counter() - start)

        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            # state_dict는 원본 텐서를 가리키니까 clone으로 복사해 둬야 다음 epoch에 안 덮여
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if val_loss < stop_below:
            stop_below, misses = val_loss * (1 - STOP_THRESHOLD), 0
        else:
            misses += 1
            if misses == patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return {"val_loss": best_loss if best_epoch else float("nan"), "best_epoch": best_epoch,
            "stopped_epoch": epoch, "final_lr": optimizer.param_groups[0]["lr"], "epoch_seconds": epoch_seconds}


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        hits = ((model(x) > 0) == (y > 0.5)).sum().item()  # logit > 0 은 확률 > 0.5
    return hits / len(y)  # float32 평균을 쓰면 sklearn 정확도와 동점이 어긋나
