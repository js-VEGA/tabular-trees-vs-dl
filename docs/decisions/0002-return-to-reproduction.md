# 0002. B(관광 데이터) 결과를 기록하고 A(재현 확장)로 돌아간다

- 날짜: 2026-12-23
- 상태: 채택 (A의 실행 조건 승인 2026-12-23, 추가 조건 승인 2026-12-24, 본 실행 승인 2026-12-24)

## 상황
0001의 B를 끝냈다. 0001의 "다시 볼 조건"(누수를 없앤 분할에서 모든 모델 쌍의 MAE 차이 신뢰구간이 0을 포함)에 해당한다.

### B 결과 (`results/compare_*.csv`, 탐색 20회, 시드 3개)
| 모델 | 시간 평가 MAE (534행) | 지역 평가 MAE (2759행) |
|---|---|---|
| LightGBM | 0.0487 | 0.0325 |
| RandomForest | 0.0482 | 0.0319 |
| MLP | 0.0467 | 0.0326 |
| 성장률 0 | 0.0467 | 0.0365 |
| 학습 평균 | 0.0478 | 0.0359 |

- 모델 쌍 3개의 차이는 두 평가 모두에서 확인하지 못했다.
- 시간 평가: 세 모델 모두 두 baseline과의 차이를 확인하지 못했다.
- 지역 평가: 세 모델 모두 두 baseline보다 MAE가 낮다. 처음 보는 지역 성능이며 예측 성능이 아니다.
- 누수 2x2(LightGBM): `results/leak2x2_*.csv`.

### 결과를 본 뒤에 한 진단 (판정에는 쓰지 않음)
시간 평가 534행. 저장된 params로 다시 학습했고 MAE가 저장값과 일치했다. 모델 값은 시드별 통계의 평균이다.

| | 평균 | 표준편차 | 타깃과의 상관 |
|---|---|---|---|
| 타깃 g12 | +0.0430 | 0.0339 | |
| LightGBM | +0.0028 | 0.0240 | 0.000 |
| RandomForest | +0.0011 | 0.0181 | -0.028 |
| MLP | +0.0057 | 0.0277 | 0.082 |
| 학습 평균 | -0.0013 | 0.0003 | |

세 모델의 예측 평균은 타깃 평균보다 약 0.04 낮고, 예측과 타깃의 상관은 0에 가깝다. 원인은 확인하지 않았다.

### 결과를 본 뒤에 추가한 baseline과 지표 (`python -m src.diagnose`, `results/diag_*.csv`)
0001의 판정은 바꾸지 않는다. 결과를 본 뒤에 추가했으므로 사전 규칙이 아니다.

**지역 평가, baseline "같은 달 평균"** (학습 fold 지역들의 같은 달 g12 평균). MAE 0.0297.

| 비교 (모델 - 같은 달 평균) | 모델 MAE | 차이 [95% CI] |
|---|---|---|
| LightGBM | 0.0325 | +0.0029 [+0.0008, +0.0051] |
| RandomForest | 0.0319 | +0.0022 [+0.0001, +0.0050] |
| MLP | 0.0326 | +0.0029 [+0.0014, +0.0044] |

세 모델 모두 같은 달 평균보다 MAE가 높다. 지역 평가에서 앞의 두 baseline보다 나았던 것은 지역 feature로 지역 차이를 맞혔다는 증거가 되지 못한다.

**시간 평가, 테스트 원점별 Spearman 상관** (지역 89개의 순위, 시드 3개 평균)

| 원점 | LightGBM | RandomForest | MLP |
|---|---|---|---|
| 202501 | -0.13 | -0.09 | 0.10 |
| 202502 | -0.00 | -0.03 | 0.10 |
| 202503 | 0.06 | 0.09 | 0.09 |
| 202504 | 0.06 | 0.03 | 0.14 |
| 202505 | 0.10 | 0.05 | 0.06 |
| 202506 | 0.05 | 0.04 | 0.14 |

상관은 -0.13에서 0.14 사이다. 신뢰구간은 계산하지 않았다.

## 선택지
- A: 재현 확장. FT-Transformer를 추가하고 탐색 횟수를 늘린다. 공개 데이터라 누구나 재현할 수 있다. 학습 시간이 길다.
- B 마무리: "차이를 확인하지 못함"을 결과로 정리하고 끝낸다. 0001의 다시 볼 조건을 따르지 않는 선택이 된다.

## 결정
A로 돌아간다. B의 결과와 0001은 그대로 둔다.

## A의 실행 조건 (결과를 보기 전에 적음, 승인 2026-12-23)

### 범위
- `reference/`의 데이터 5개, 학습 4000행, validation 1000행, test 3000행, 시드 2개(0, 1).
- 조건 2개: 기본, 무작위 회전(`reference/repro_small.py`의 `rot`: 정규분위수 변환 뒤 무작위 직교행렬을 곱함).
- 모델 4개: HistGBT, RandomForest, MLP, FT-Transformer.
- 지표: test accuracy. 설정은 validation accuracy로만 고른다.
- 노이즈, feature 제거, 타깃 스무딩 조건은 이번에 넣지 않는다.

### 탐색과 실행 수
- 네 모델 모두 random search 10회(첫 회는 기본값).
- 총 800회 학습(5 x 시드 2 x 조건 2 x 모델 4 x 10). FT-Transformer는 200회.
- FT-Transformer와 MLP 1회는 최대 300 epoch, validation loss가 40 epoch 동안 좋아지지 않으면 중단.
- 변경 기록(2026-12-24, 본 실행 전): 처음에는 FT-Transformer 최대 100 epoch, patience 16이었다. 원본 설정에 맞춰 바꿨다.

### 구현과 역할
- feature tokenizer와 attention은 내가 직접 작성하고 Claude가 검토한다.
- 학습 루프, 데이터 로딩, 저장, 집계는 Claude가 써도 된다.
- 변경 기록(2026-12-24): FeatureTokenizer는 안내를 받아 내가 작성했다. MultiheadAttention은 Claude Code가 작성했다. 추가 조건의 초기화와 residual dropout도 Claude Code가 맡는다.

### 실행 순서
1. 직접 작성한 FT-Transformer 검토를 끝낸다.
2. **T4에서 epoch 시간을 먼저 잰다** (데이터 5개 각각, 방법은 아래 "시간 추정"). 전체 추정을 적고, 상한을 넘으면 본 실행을 하지 않고 다시 정한다.
3. 본 실행. **학습 1회가 끝날 때마다 결과 1행을 파일에 저장**한다(키: 데이터, 시드, 조건, 모델, 탐색 번호). 다시 시작하면 저장된 키는 건너뛴다.
4. T4 세션의 로컬 저장소는 사라질 수 있으므로 결과 파일은 세션 밖에 남는 곳(Drive 등)에 둔다.

- 실행 장치: FT-Transformer와 MLP는 T4(총 벽시계 상한 10시간), HistGBT와 RandomForest는 로컬 PC의 CPU. 탐색 횟수는 모델마다 다르게 줄이지 않는다.
- 상한 안에 못 끝낸 칸은 표에 "미실행"으로 둔다.

### 성공 기준
"트리"는 데이터, 시드, 조건마다 HistGBT와 RandomForest 중 **validation accuracy가 높은 쪽**으로 고정한다. 데이터셋 값은 시드 2개 평균이다. validation accuracy가 같으면 탐색 번호가 빠른 설정을, 두 트리가 같으면 HistGBT를 쓴다.

1. 기본 조건: 5개 중 4개 이상에서 `트리 - FT-Transformer >= 0`이고 5개 평균 차이가 0보다 크면 "트리 우위 방향 재현".
2. 회전 조건: 회전에 의한 하락(기본 - 회전)이 5개 중 4개 이상에서 트리가 FT-Transformer보다 크고, 5개 평균으로도 크면 "트리가 회전에 더 약한 방향 재현".

- 기준을 채우지 못하면 "재현하지 못함"이라고 쓴다.
- 데이터셋 5개의 값과 차이(기본, 회전, 하락)를 **모두** 표로 보고한다. MLP도 같은 표에 넣되 판정에는 쓰지 않는다.
- 한 칸(데이터, 시드, 조건, 모델)의 탐색 10회가 다 끝나지 않으면 그 칸은 "미실행"이고, 미실행이 있으면 그 기준은 판정하지 않는다.
- FT-Transformer와 MLP는 실행마다 멈춘 epoch과 가장 좋았던 epoch을 저장하고, 최대 epoch(300)에 닿은 실행의 비율을 결과와 함께 보고한다.
- 데이터 5개, 시드 2개로는 통계적 확신이 약하다. 방향이 우연히 4/5 이상 나올 확률은 약 19%다. 유의성 주장은 하지 않는다.

### 학습 시간 참고값 (CPU, 대용 모델)
FT-Transformer 기본 크기(폭 192, 3블록, 8헤드)의 대용 모델(torch 내장 TransformerEncoder), 배치 256, CPU 16스레드, 난수 데이터.

| 학습 행 | feature | epoch당 | 100 epoch 환산 |
|---|---|---|---|
| 4000 | 10 | 3.3~4.0초 | 약 6분 |
| 4000 | 26 | 9.3~9.5초 | 약 16분 |

FT-Transformer 200회를 모두 100 epoch으로 돌리면 CPU로 약 29시간이다(추정). T4에서는 재지 않았다.

## 추가 조건: 탐색 공간과 학습 설정 (승인 2026-12-24)

기준: `LeoGrin/tabular-benchmark` 커밋 `9d54cf53d9fd3159e367e70a00005f4fcbf2c79d`의 `src/configs/model_configs/`. 첫 회는 기본값, 2~10회는 random search다. 뽑는 난수는 데이터 시드로 고정해 데이터셋과 조건이 같은 설정을 쓴다. 설정은 validation accuracy로 고른다.

### FT-Transformer (`ft_transformer_config.py`, `skorch_config.py`)
| 항목 | 기본값 (1회) | 탐색 (2~10회) |
|---|---|---|
| d_token (8의 배수로 내림) | 192 | 64~512 균등, 정수 |
| 블록 수 | 3 | 1~6 균등, 정수 |
| head 수 | 8 | 8 |
| FFN 배율 (ReGLU) | 4/3 | 균등 2/3~8/3 |
| attention dropout | 0.2 | 균등 0~0.5 |
| FFN dropout | 0.1 | 균등 0~0.5 |
| residual dropout | 0 | 균등 0~0.5 |
| lr | 1e-4 | 로그균등 1e-5~1e-3 |
| weight decay | 1e-5 | 로그균등 1e-6~1e-3 |
| batch | 512 | {256, 512, 1024} |
| lr_scheduler | False | {True, False} |

optimizer는 AdamW이고 weight decay는 원본처럼 모든 파라미터에 적용한다.

원본과 다르게 하는 부분:
| 항목 | 원본 | 여기 | 이유 |
|---|---|---|---|
| kv_compression | 기본 True(headwise), 탐색 {True, False} | 항상 False | 직접 구현한 attention에 없는 Linformer 층이다. FT-Transformer 원 구조와의 비교에는 필요 없다 |
| 중단용 데이터 | 학습 데이터의 20%를 떼어 씀(skorch 기본값) | validation 1000행 | 학습 4000행을 모두 학습에 쓴다. 같은 1000행으로 중단과 설정 선택을 모두 하므로 신경망의 validation 점수는 원본보다 낙관적일 수 있다 |
| 마지막 블록 | CLS만 query | 모든 토큰이 query | 뼈대가 이렇게 되어 있다. CLS 출력은 같고 속도만 조금 느리다 |

residual dropout은 원본처럼 attention과 FFN의 출력에, 입력을 더하기 전에 적용한다.

### 신경망 학습 규칙 (FT-Transformer와 MLP 공통, `skorch_models.py`와 skorch 0.10.0의 기본값)
- 최대 300 epoch. validation loss가 최저값보다 0.01% 넘게 좋아지지 않은 epoch이 40번 이어지면 중단한다.
- 가중치는 validation loss가 가장 낮았던 epoch으로 되돌린 뒤 accuracy를 계산한다.
- lr_scheduler가 True면 `ReduceLROnPlateau`(patience 30, factor 0.2, min_lr 2e-5)를 epoch마다 적용한다. 원본은 skorch 기본값 때문에 validation loss가 아니라 **train loss**(학습 모드에서 배치별 loss를 행 수로 가중 평균)를 본다. 그대로 따른다.
- 원본은 출력 2개와 cross-entropy를, 여기서는 logit 1개와 binary cross-entropy를 쓴다. 이진 분류에서 같은 확률 모델이다.

### MLP (`mlp_config.py`)
`src/mlp.py`의 `MLP`를 그대로 쓰고(출력 1개를 logit으로) AdamW로 학습한다.
| 항목 | 기본값 | 탐색 |
|---|---|---|
| 은닉층 수 | 4 | 1~8 균등, 정수 |
| 너비 | 256 | 16~1024 균등, 정수 |
| dropout | 0 | 0 |
| lr | 1e-3 | 로그균등 1e-5~1e-2 |
| weight decay | 0.01 (AdamW 기본) | 0.01 |
| batch | 512 | {256, 512, 1024} |
| lr_scheduler | True | {True, False} |

원본과 다르게: 입력 embedding 층(`d_embedding`)이 없다(`src/mlp.py`를 바꾸지 않는다). 중단용 데이터는 FT-Transformer와 같다. `reference/`의 sklearn MLP는 쓰지 않는다.

### HistGBT (`hgbt_config.py`), optimizer와 batch 없음
기본값은 sklearn 기본값. 탐색: learning_rate 로그정규(중앙 0.01, sigma ln 10), max_leaf_nodes 정규(31, 5) 반올림, max_depth {없음, 2, 3, 4} 확률 {0.1, 0.1, 0.7, 0.1}, min_samples_leaf 정규(20, 2) 반올림, max_iter 1000, early stopping(학습 데이터의 0.2, 20회).

### RandomForest (`rf_config.py`), optimizer와 batch 없음
기본값은 sklearn 기본값. 탐색: n_estimators 250, max_features {sqrt, sqrt, log2, 전체, 0.1~0.9(0.1 간격)}, max_depth {없음, 2, 3, 4} 확률 {0.7, 0.1, 0.1, 0.1}, min_samples_split {2, 3} 확률 {0.95, 0.05}, min_samples_leaf 로그균등 1.5~50.5 정수, bootstrap {True, False}, min_impurity_decrease {0, 0.01, 0.02, 0.05} 확률 {0.85, 0.05, 0.05, 0.05}, criterion {gini, entropy}.

### 전처리
네 모델 모두 `reference/`처럼 학습 데이터로 fit한 정규분위수 변환을 거치고, 회전 조건은 그 뒤에 회전한다. 원본은 신경망에만 이 변환을 적용하므로 트리 입력이 원본과 다르다. 네 모델이 같은 입력을 받게 하려는 것이다.

### 초기화 (원본에 맞춘다)
원본은 q, k, v, out의 bias를 0으로 초기화한다(`src/models/tabular/bin/ft_transformer.py`에서 확인). 승인 전 구현은 `nn.Linear` 기본값(균등 난수)이었다. 원본에 맞춘다.
- `MultiheadAttention.__init__`에 `nn.init.zeros_` 4줄. 가중치는 양쪽 모두 기본값이라 바꾸지 않는다(원본의 xavier는 설정이 kaiming이라 적용되지 않는다).
- CLS 토큰도 같이 맞춘다: 원본은 균등분포 범위 1/sqrt(d_token), 승인 전 뼈대는 정규분포였다. tokenizer의 초기화는 이미 같다.

### 시간 추정 (T4, 본 실행 전)
- 시드 0과 1에서 뽑힌 설정 전부를 데이터 5개에서 잰다. 모델마다 시드별 10개, 기본값이 겹치므로 서로 다른 설정은 19개다.
- 설정마다 준비용 1 epoch을 돌린 뒤 3 epoch의 시간을 재고 중앙값을 쓴다. validation loss 계산 시간도 포함한다.
- 전체 추정 = (epoch 시간 x 300)을 본 실행의 신경망 400회에 대해 더한 값. 두 조건은 입력 크기가 같아 같은 시간을 쓴다. 조기 중단을 빼고 계산하므로 상한에 가까운 값이다.
- 이 값이 **10시간을 넘으면 본 실행을 하지 않고 다시 정한다.**
- 시간을 잴 때는 시간과 validation loss만 기록한다. test 데이터는 읽은 뒤 바로 버리고 accuracy는 계산하지 않는다.
- 앞의 참고값(CPU 29시간)은 기본 크기, 100 epoch 기준이라 이 추정에 쓰지 않는다.

### T4 측정 결과와 본 실행 승인 (2026-12-24)
- 코드 커밋 `a432bee413bd0e4ebba9451455b95dee27c4ceab`, Colab T4. 데이터 분할 20개가 PC 기준값과 같았다.
- 설정 190개를 쟀고 전체 추정은 10.0시간으로 출력됐다. 출력된 190줄로 다시 계산하면 약 9.96시간이라 상한 10시간 이내다.
- 본 실행을 승인한다. 신경망은 시간 측정과 같은 커밋과 같은 Drive 폴더를 쓰고, 트리는 로컬 PC에서 돌린다.
- 집계는 신경망 400회와 트리 400회가 모두 끝난 뒤에 한다. 그 전에는 accuracy를 보지 않는다.

## 근거
- 0001의 다시 볼 조건에 해당한다.
- B의 시간 평가는 모델 사이, 모델과 baseline 사이 차이를 확인하지 못했다. 지역 평가에서는 세 모델 모두 같은 달 평균보다 MAE가 높았다. 관광 데이터로는 "트리가 맞았나"에 답하지 못했다.

## 다시 볼 조건
- T4 측정 추정이 10시간을 넘는 경우.
- 직접 작성한 FT-Transformer의 epoch 시간이 대용 모델과 크게(2배 이상) 다른 경우, 시간 추정을 다시 한다.
