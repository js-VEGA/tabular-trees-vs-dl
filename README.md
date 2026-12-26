# tabular-trees-vs-dl

> **회전 전 데이터에서 트리가 FT-Transformer보다 낫다는 결과는 재현하지 못했다(5개 중 1개, 평균 차이 -0.0024). 무작위로 회전하면 트리가 더 많이 떨어지는 방향은 재현했다(5개 중 4개, 하락 차이 평균 +0.0240).**

| 지표 (test accuracy) | 내 결과 | 기준 (결과를 보기 전에 정함) | 비고 |
|---|---|---|---|
| 1. 회전 전: 트리 - FT-Transformer | 0 이상인 데이터 1/5, 평균 -0.0024 | 4/5 이상이고 평균 > 0 | **재현하지 못함** |
| 2. 회전 후 하락: 트리 - FT-Transformer | 0보다 큰 데이터 4/5, 평균 +0.0240 | 4/5 이상이고 평균 > 0 | **트리가 회전에 더 약한 방향 재현** |

| 데이터 5개 평균 | 회전 전 | 회전 후 | 하락 |
|---|---|---|---|
| 트리 | 0.8680 | 0.8174 | 0.0506 |
| FT-Transformer | 0.8704 | 0.8438 | 0.0266 |
| MLP (판정에 쓰지 않음) | 0.8526 | 0.8505 | 0.0021 |

![왼쪽은 회전 전 트리와 FT-Transformer의 test accuracy 차이, 오른쪽은 회전으로 떨어진 모델별 test accuracy](results/figures/main.png)

"트리"는 데이터, 시드, 조건마다 HistGBT와 RandomForest 중 validation accuracy가 높은 쪽이다. 데이터셋별 값은 [`results/repro_accuracy.csv`](results/repro_accuracy.csv)에 있다.

## 문제
Grinsztajn et al. (2022)은 중간 크기의 정형 데이터에서 트리 모델이 딥러닝보다 낫고, feature를 무작위로 회전하면 순위가 뒤집혀 신경망이 앞선다고 보고했다. 줄인 조건에서도 (1) 회전 전 트리 우위와 (2) 트리가 회전에 더 약한 방향이 나오는지 확인한다.

## 방법
1. 논문 벤치마크의 수치 feature 분류 데이터 5개(MagicTelescope, credit, california, house_16H, pol)를 학습 4000행, validation 1000행, test 3000행으로 나눈다. 시드는 2개다.
2. 같은 전처리(정규분위수 변환)를 거친 입력을 그대로 쓰는 조건과, 무작위 직교행렬로 회전한 조건을 만든다.
3. HistGBT, RandomForest, MLP, FT-Transformer를 random search 10회씩 학습한다(총 800회). 설정은 validation accuracy로만 고른다.
4. 결과를 보기 전에 적어 둔 기준 두 개로 판정한다. 모델 설정과 학습 규칙은 [결정 0002](docs/decisions/0002-return-to-reproduction.md)에 있다.

## 재현
저장된 실행 결과 800행에서 집계표와 그림을 다시 만든다.
```bash
pip install -r requirements.txt
python -m src.repro_report && python -m src.repro_figure   # results/repro_*.csv 집계 3개와 results/figures/main.png
```

학습부터 다시 하려면 새 폴더를 쓴다. `results/`를 그대로 쓰면 이미 저장된 실행은 건너뛴다.
```bash
python -m src.repro --task data                      # 데이터 5개 다운로드, sha256 확인
python -m src.repro --task trees --out results_new   # CPU, 트리 400회
python -m src.repro --task time --out results_new    # T4, 시간 측정 (nn 전에 필요)
python -m src.repro --task nn --out results_new      # T4, 신경망 400회
python -m src.repro_report --out results_new && python -m src.repro_figure --out results_new
```
환경: 트리는 로컬 CPU, 신경망은 Colab T4 x1. 저장된 학습 시간의 합은 트리 약 4분, 신경망 약 4.4시간이다. Colab에서는 `requirements.txt`와 다른 기본 설치 버전을 썼고, 데이터 분할이 PC와 같은지 확인한 뒤 돌렸다([노트북](notebooks/colab_main.ipynb)). 다시 학습하면 라이브러리 버전과 병렬 계산 때문에 일부 행의 값이 조금 다를 수 있다.

## 한계
- 논문 대비 줄인 것
  - 데이터 5개와 시드 2개뿐이다. 통계적 유의성은 주장하지 않는다.
  - 학습 데이터는 4000행이다. 논문은 최대 10,000행이다.
  - 탐색은 모델마다 10회다(첫 회는 기본값). 논문 벤치마크의 탐색은 데이터셋마다 약 400회다.
- 데이터를 고를 때 논문 그림 24(회전 실험의 데이터셋별 결과)를 확인하지 않았다. 결과를 본 뒤 눈으로 읽어 보니, 이 5개의 회전 전 조건에서 트리가 뚜렷하게 높은 것은 california뿐이다. 그래서 기준 1의 실패는 논문 전체 평균의 결론을 반박하지 않는다. 기준 1의 판정은 그대로 "재현하지 못함"이다.
- 회전 하락 차이의 평균은 대부분 pol에서 나왔다(5개 차이의 합 중 약 67%). pol을 뺀 4개 평균은 +0.0100이다.
- 논문 수치와의 차이와 이유: 논문 수치와 직접 비교하지 않았고 방향만 판정했다. 위의 축소와, 원본과 다르게 한 부분(조기 중단에 validation 1000행 사용 등, [결정 0002](docs/decisions/0002-return-to-reproduction.md))이 결과에 준 영향은 따로 확인하지 않았다.
- 신경망 400회 중 56회(14%)는 최대 300 epoch에 닿았다. 더 학습하면 값이 달라질 수 있다.

## 결정 기록
- [0001 재현 범위](docs/decisions/0001-reproduction-scope.md): 관광 데이터 적용을 먼저 하고 재현 확장을 미룸
- [0002 재현 확장](docs/decisions/0002-return-to-reproduction.md): 관광 데이터 결과, 이 재현의 조건과 성공 기준, 판정

## AI 도구 사용
- **내가 한 것:** `FeatureTokenizer` 작성(Claude의 안내를 받음), 실험 범위, 조건, 성공 기준의 결정과 승인, Colab 본 실행.
- **Claude(별도 대화)가 한 것:** `reference/`의 작은 재현 코드, 데이터 5개 선정, `FeatureTokenizer` 작성 안내, 코드와 결과 검토, 논문 그림 24 확인.
- **Claude Code가 쓴 것:** `MultiheadAttention`과 FT-Transformer의 나머지 부분(블록, 초기화, residual dropout), MLP, 데이터 분할, 학습, 탐색, 저장, 집계, 그림 코드, 테스트, Colab 노트북, 결정 기록과 이 README의 초안.

## 참고
- 논문: Grinsztajn, Oyallon, Varoquaux, [Why do tree-based models still outperform deep learning on tabular data?](https://arxiv.org/abs/2207.08815) (NeurIPS 2022 Datasets and Benchmarks)
- FT-Transformer: Gorishniy et al., [Revisiting Deep Learning Models for Tabular Data](https://arxiv.org/abs/2106.11959) (NeurIPS 2021)
- 공식 코드: [LeoGrin/tabular-benchmark](https://github.com/LeoGrin/tabular-benchmark)
- proofbook 노트: 아직 없음
