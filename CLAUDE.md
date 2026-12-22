# tabular-trees-vs-dl

논문 축소 재현 + 확장 실험 1개. 설계: docs/plan.md, 결정 기록: docs/decisions/

## 역할 분담
- 모델 핵심(attention, LoRA 레이어, 디코딩 수식, feature tokenizer 등)은 내가 직접 쓴다. 너는 리뷰와 버그 설명만. 내가 막혀서 요청하면 힌트부터 주고, 정답 코드는 두 번째 요청 때 준다.
- 데이터 로더, 학습 루프 보일러플레이트, 로깅, 그림 그리기는 네가 써도 된다.
- 새로 나오는 PyTorch 문법(nn.Module, .view(), .to(device), 데코레이터 등)은 반말 한 줄 주석으로 설명하고, 클래스 문법은 C++와 비교한다.

## 실험 규칙
- 모든 설정은 configs/*.yaml, 시드 고정, 결과는 results/*.csv
- 그림은 results/*.csv에서만 그린다
- T4 16GB 한 장 기준. 넘으면 먼저 말해줘.
- 결과 수치를 추정하거나 지어내지 않는다. 안 돌린 실험은 표에 "미실행".
- 논문 수치와 차이가 크면 숨기지 말고 가능한 이유(데이터 크기, 튜닝 예산, 학습 시간)를 README 한계 칸에 적는다.

## 범위가 바뀔 때
- 범위를 줄이거나 무언가를 버려야 하면 멈추고 선택지 2개를 보여준다. 내가 고르면 docs/decisions/NNNN-제목.md로 기록한다.

## 커밋
- feat|fix|refactor|perf|exp|docs|chore: 한국어 요약 60자 이내. 실험 실행 기록은 exp:
- 커밋 메시지는 proofbook 작업 로그에 그대로 공개된다.

## 완료
- README의 재현 명령 한 줄로 results가 다시 만들어지는지 확인하고 끝낸다.
- README 첫 화면: headline 한 줄, 결과표, 그림 1장. 이 내용이 proofbook 프로젝트 파일의 headline, results와 같아야 한다.
