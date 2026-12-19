# 과거 피드백의 자유 서술 문장

그룹에 최근 피드백을 더하면 Coreutils 별도 입력에서 세 필드 순서 모두 적중이 증가했다. 같은 커밋의 정답을 이미 본 뒤 세운 탐색적 원인 검증이다. 조건은 새 추론 전에 고정했다.

각 커밋의 실제 과거 피드백에서 날짜, 커밋, 관측 mutant 수, 실행 쌍 수와 witness 수를 유지한다. (1) 원래 텍스트, (2) 자유 서술 summary 필드 제거, (3) summary 문자열 내부에 완전히 포함되는 모델 토큰만 무의미한 단일 토큰으로 치환한 길이 일치 대조를 비교한다. 세 번째 조건은 JSON 경계에 걸친 토큰을 보존한다. 각 조건은 같은 과거 상태에서 내리는 다음 선택 하나의 효과를 측정한다. 이전 커밋을 다시 학습하거나 다른 피드백 이력으로 재생성하지 않는다.

과거가 없는 경우 기존의 동일 입력 점수를 재사용한다. 키 순서 세 종류 및 기존 예산을 유지한다. 원래 입력과 별도 입력에서 모두 채점하고, 서술이 두 대조보다 높은 순서 수를 공개한다. 마스킹 문장은 인위적인 입력이므로 두 대조가 서로 다르면 효과의 원인 해석을 제한한다. 재실행은 기존 GPU 환경에서 저장소 루트에서 진행한다.

```bash
python src/history_selection/robustness/feedback.py --gpus 0,1,2,3
python src/history_selection/robustness/feedback_report.py --output .local/datasets/mutation-selection/feedback-report
```
