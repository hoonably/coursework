다음 에이전트들이 동작하는 모습을 데모로 만들거임

# Concept
- regression mutation testing할 때 엄청 오래걸리기 때문에 ai로 test skip하는게 중요함
- 하지만 기존 LLM 기반 방식은 training된 환경에서 벗어나면 test skip 퍼포먼스가 떨어짐. training하면 되지만 오버헤드 심함
- agentic system을 만들어서 test skip 퍼포먼스 메트릭을 떨어뜨리지 않으면서 adapt해보자

# Agentic System

## Mutant Filtering Agent
- 필요없는 mutant를 필터링
- input
  - mutant
  - original method
  - commit diff
  - (optional) feedback agent의 feedback
- output
  - top k ranking


## Test Filtering Agent
- 필요없는 test를 필터링, 필요한 테스트는 실행, 실행안해도 확실하면 실행 결과를 예측
- input
  - top k 걸러진 mutant
  - previous execution history
  - (optional) feedback agent의 feedback
- output
  - 실행 또는 예측 결과

## Feedback Agent
- commit selection과 test filtering을 다음에 더 잘할 수 있도록 피드백을 만들어줌
- 한 커밋마다 동작, commit aware mutant에 대해서만 동작
- test filtering과 mutant selection을 더 잘할 수 있도록 피드백
- input
  - mutant
  - original method
  - test suite
  - commit diff
  - execution result

# 데모 제작 가이드라인
- 시각적으로 구성할 것
- mutant, commit diff 이런걸 다 따로 만들지 말고 가능하면 original method에 합쳐서 보여줄것
- agent를 시각적으로 그릴 것
- output은 특히 시각적으로 구성할 것
  - 단순히 결과를 때려박지말고 직관적인 것을 이용
- input output 예시를 넣을 것
- 최대한 기존 결과를 활용
  - DeltaAgent 폴더를 잘 뒤져보면 Coreutils, commons-cli, commons csv 그런 실행결과를 적극 활용해서 입힐것
  - 그러나 그렇다고 완전히 따라할필요없고 니가 가짜로 이해에 도움이 된다면 코드를 덧붙이거나 약간 생략해도됨
- interactive한 웹페이지로 만들것, demo/gyu에 만들면됨
