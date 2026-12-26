# 트리 vs 딥러닝, 내 데이터로 다시 묻기

- 논문: Grinsztajn, Oyallon, Varoquaux. *Why do tree-based models still outperform deep learning on typical tabular data?* NeurIPS 2022 Datasets and Benchmarks, arXiv 2207.08815
- 보조 논문: Gorishniy et al. *Revisiting Deep Learning Models for Tabular Data* (FT-Transformer), NeurIPS 2021
- 레포: `js-VEGA/tabular-trees-vs-dl` (public). 코드와 결과만 올리고, 내 공모전 데이터 파일은 공개 확인 전까지 커밋하지 않는다
- proofbook 연결: `papers: [grinsztajn-2022, ft-transformer-2021]`, 관광 데이터랩 프로젝트가 이 프로젝트를 가리키는 연결(`extends`)

## 왜 이 프로젝트인가
관광 데이터랩 워케이션 지수에서 "소규모 정형 데이터라 Transformer 대신 트리+SHAP"을 골랐다. 그 판단의 근거가 이 논문이었다. 이번에는 논문을 읽는 데서 그치지 않고, 내 공모전 데이터에서 그 판단이 맞았는지 누수 없는 평가로 확인한다. 논문 재현 확장은 뒤로 미뤘다(결정 기록 0001).

## 질문
1. 누수를 없앤 분할과 같은 튜닝 예산에서 트리 모델(LightGBM, RandomForest)이 MLP보다 나은가? 그때 트리를 고른 판단은 맞았나?
2. 세 모델은 baseline(성장률 0, 학습 데이터 평균)보다 나은가?
3. 기존 설계의 성능은 라벨 겹침과 feature 누수에 각각 얼마나 기댔나? (LightGBM 2×2)

논문이 든 원인(무의미한 feature, 무작위 회전)의 직접 실험은 재현 확장(A)과 함께 미룬다. 방향만 `reference/`의 작은 재현에서 확인했다.

## 범위 (결정 기록 0001로 확정)
| 항목 | 내용 |
|---|---|
| 데이터 | 관광 데이터랩 패널 (89개 지역 × 54개월). 데이터 파일은 커밋하지 않는다 |
| 타깃 | 12개월 선행 방문자 성장률 g12 |
| 모델 | LightGBM, RandomForest, MLP |
| baseline | 성장률 0, 학습 데이터 평균 |
| 분할 | 매월 재학습(원점 t−12 이하 학습, 테스트 2025-01~06) + 지역 GroupKFold 5-fold 별도 보고 |
| feature | 누수 22개를 뺀 58개 |
| 튜닝 | 모델마다 random search 20회, 학습 데이터 안의 GroupKFold로만 |
| 반복 | 시드 3개 |
| 지표 | MAE. 모델 간 차이는 지역 부트스트랩 95% 신뢰구간 |
| 비교 | LightGBM 2×2: (기존 분할 / 매월 재학습) × (feature 80 / 58) |
| 미룸 | 벤치마크 재현 확장, FT-Transformer (작은 재현은 `reference/`) |

## 직접 쓸 것 / 맡길 것
- 직접: MLP 모델 클래스 (`src/mlp.py`)
- 맡김: 데이터 로딩·전처리, 학습 루프, baseline, 튜닝 루프, 부트스트랩, 결과 CSV 저장, 그림
- 변경 기록: MLP는 Claude Code가 작성했다

## 완료 기준
- [ ] README 첫 화면: headline, 결과표, 대표 그림
- [ ] `python -m src.run --config configs/main.yaml` 한 줄로 results 재생성
- [ ] 결과 CSV와 그림이 results/에 있음
- [ ] 논문 노트 2편 proofbook `/papers`에 등록
- [ ] proofbook 프로젝트 항목 + 관광 데이터랩 항목 연결
- [ ] 결정 기록 1장 이상

## headline 형식 (숫자는 실험 후)
"누수 없는 분할에서 MLP − LightGBM MAE 차이 X (95% CI [a, b]). 기존 설계의 MAE는 라벨 겹침으로 Y, feature 누수로 Z만큼 달라졌다"
