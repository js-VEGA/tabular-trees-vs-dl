# 트리 vs 딥러닝, 내 데이터로 다시 묻기

- 논문: Grinsztajn, Oyallon, Varoquaux. *Why do tree-based models still outperform deep learning on typical tabular data?* NeurIPS 2022 Datasets and Benchmarks, arXiv 2207.08815
- 보조 논문: Gorishniy et al. *Revisiting Deep Learning Models for Tabular Data* (FT-Transformer), NeurIPS 2021
- 레포: `js-VEGA/tabular-trees-vs-dl` (public). 내 공모전 데이터 부분은 공개 확인 전까지 별도 private 레포 또는 로컬
- proofbook 연결: `papers: [grinsztajn-2022, ft-transformer-2021]`, 관광 데이터랩 프로젝트가 이 프로젝트를 가리키는 연결(`extends`)

## 왜 이 프로젝트인가
관광 데이터랩 워케이션 지수에서 "소규모 정형 데이터라 Transformer 대신 트리+SHAP"을 골랐다. 그 판단의 근거가 이 논문이었다. 이번에는 논문을 읽는 데서 그치지 않고, (1) 논문의 핵심 결과를 작게 다시 만들고, (2) 논문이 제시한 원인을 직접 실험하고, (3) 내 공모전 데이터에서도 같은 결론이 나오는지 숫자로 확인한다.

## 질문
1. 같은 튜닝 예산에서 트리 모델(RF, XGBoost)이 MLP·FT-Transformer보다 나은가? (논문 재현)
2. 왜 그런가? 논문이 든 원인 중 두 가지를 직접 확인한다.
   - 무의미한 feature에 MLP가 더 약한가?
   - 데이터를 무작위로 회전하면 트리가 손해를 보고 MLP는 그대로인가? (트리는 축에 맞춰 자르고, MLP는 회전에 무관한 구조라서)
3. 내 공모전 데이터에서도 같은 결론인가? 그때 트리를 고른 판단은 맞았나?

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
| 비교 | LightGBM 누수 있음/없음 |
| 미룸 | 벤치마크 재현 확장, FT-Transformer (작은 재현은 `reference/`) |

## 직접 쓸 것 / 맡길 것
- 직접: MLP 모델 클래스, FT-Transformer의 feature tokenizer와 [CLS] 토큰 부분, 무작위 회전 변환(직교 행렬 생성과 적용)
- 맡김: 데이터 다운로드·전처리, 튜닝 루프, 결과 CSV 저장, 그림

## 완료 기준
- [ ] README 첫 화면: headline, 결과표, 대표 그림
- [ ] `python -m src.run --config configs/main.yaml` 한 줄로 results 재생성
- [ ] 결과 CSV와 그림이 results/에 있음
- [ ] 논문 노트 2편 proofbook `/papers`에 등록
- [ ] proofbook 프로젝트 항목 + 관광 데이터랩 항목 연결
- [ ] 결정 기록 1장 이상

## headline 형식 (숫자는 실험 후)
"데이터셋 3개 중 X개에서 XGBoost 우세, 무의미 feature를 섞으면 MLP −Y%p · 트리 −Z%p"
