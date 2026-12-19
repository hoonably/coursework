# AI-based Regression Mutation Testing (AI-ReMT)

## 1. Objective

Mutation Testing 과정에서 redundant test execution을 최소화하여
전체 Mutation Testing 시간을 단축한다.

기존 ReMT의 History 기반 결과 재사용 방식을 AI 기반으로 확장한다.

- Test Execution 여부 및 실행 순서 결정
- 이전 Mutation Testing 결과 재사용
- 실행하지 않은 Test의 Kill / Not Kill 예측
- 누적된 History와 분석 결과를 기반으로 의사결정 개선
- LLM Inference Overhead 최소화

## Setting

### Dataset
commons-io (http://arxiv.org/pdf/2112.14566 참고)

https://mutationtesting-user.github.io/evolve-mutation.github.io/

커밋수 적당히 pilot 용도로(실험 한번돌릴때 3분 넘지 않도록)

### baseline
- 그냥 mutation testing
- ReMT


### Partial / Full Mutation Testing
Partial mutaiton testing
where a mutant is only run until it is killed


### Model
gpt-6.1-terra (reasoning low or logit prob)



## 2. Agent Architecture

### 2.1. Test Prioritization Agent

Mutant별 Test 실행 순서를 결정한다.
- 이전 버전에서 mutant의 kill, reachability, infection, propagation 정보를 바탕으로 순위 정함
- mutant 죽일 가능성이 높은 걸 먼저 선택함으로써 partial mutation testing에서 speed up을 노림

- Model: Lightweight Ranking / Decision Model
- Input:
  - Test Method
  - Mutation Method
  - Commit Diff
  - Execution History
  - RIP Analysis History
  - Test Execution Time
- Output:
  - Prioritized Test List
- 참고
  - partial mutation testing에만 적용(mutant가 kill되면 나머지 그 mutant에 대한 나머지 테스트 실행 X)

Kill 가능성이 높고 실행 비용이 낮은 Test를 우선 배치한다.

### 2.2. Execution Decision Agent

각 Mutant-Test Pair를 어떻게 처리할지 결정한다.

- 재사용의 경우 동일 mutant-동일 test에 대해서만 후보가 될 수 있음
  - 동일 mutant: 
    - 이전 버전과 현재 버전의 변이 대상 CFG node가 서로 대응함.
    - 동일한 mutation operator가 동일한 상대적 위치에 적용됨.
  - 동일 테스트
    - 해당 테스트가 이전 버전과 현재 버전 모두에 존재해야 함.
    - 테스트 코드가 수정되었다면 변경 영향 분석을 통해 재사용 가능 여부를 판단함.



동일한 mutation operator가 동일한 상대적 위치에 적용됨.

- Model: Lightweight Decision Model
- Input:
  - Test Method
  - Mutation Method
  - Commit Diff
  - Execution History
  - RIP Analysis History
  - additional context from context agent (optional)
- Output:
  - EXECUTE: 실제 Test 실행
  - PREDICT: Result Prediction Agent 호출
  - REUSE: 이전 실행 결과 재사용
  - SKIP: 실행 불필요
  - 추가 컨텍스트 요청

실제 실행 비용과 Prediction 비용을 고려하여 결정한다.
단순한 판단에 LLM Reasoning Model을 사용하지 않는다.

### 2.3. Result Prediction Agent

실제 Test Execution 없이 Mutation Testing 결과를 예측한다.

- Model: LLM Reasoning Model
- Input:
  - Test Method
  - Mutation Method
  - Commit Diff
  - Relevant History (optional)
  - Additional Context (Optional)
- Output:
  - Kill / Not Kill
  - Confidence Score
  - Prediction Rationale

- 참고사항
  - 필요한 경우 Context Agent에 추가 Context를 요청한다.
  - history는 비슷한 test, 비슷한 mutant에 대한걸 가져온다
  




### 2.4. Context Agent

Result Prediction 또는 Execution Decision Agent에 필요한 추가 코드 정보를 수집한다.

- Model: Static Analysis / Code Retrieval
- Input:
  - Context Request
  - Repository
- Output:
  - Related Methods
  - Class / Field Information
  - Call Relationships
  - Relevant Code Changes

요청이 있을 때만 동작하며 필요한 Context만 수집한다.
복잡한 Context 탐색에 한해 LLM을 사용한다.

### 2.5. Reflection Agent

실제 실행 결과와 예측 결과를 분석하고
향후 의사결정에 활용할 Feedback을 생성한다.

- k횟수마다 batch 단위로 실행
- 그냥 깡 mutation 실행했을 때는 반드시 수행

- Model: LLM Reasoning Model
- Input:
  - Execution Decision
  - Predicted Result
  - Actual Execution Result
  - Execution Trace (Optional)
  - Commit Diff
- Output:
  - RIP Analysis
  - Decision Feedback
  - Prediction Feedback
  - Prioritization Feedback

분석 항목:

- 해당 Test가 Mutant를 Kill한 이유 또는 실패한 이유
- Execution Decision의 적절성
- Prediction의 정확성 및 오류 원인
- 이후 Revision에서 결과를 재사용할 수 있는 조건

RIP Analysis:

- Reachability: Mutation Statement에 도달하는가?
- Infection: Mutation으로 인해 프로그램 상태가 변경되는가?
- Propagation: 변경된 상태가 관측 가능한 Test 결과에 영향을 주는가?

모든 Mutant-Test Pair를 분석하지 않고,
새로운 사례, 예측 오류 및 불확실한 사례를 중심으로 분석한다.

## 3. History & Analysis Store

Revision별 Mutation Testing 결과와 분석 정보를 저장한다.

- Commit ID / Commit Diff
- Mutant ID / Test ID
- Execution Decision
- Actual Execution Result
- Predicted Result / Confidence Score
- Test Execution Time
- RIP Analysis
- Reflection Feedback

실제 실행 결과, 재사용 결과, 예측 결과를 구분하여 저장한다.
검증되지 않은 예측 결과를 Ground Truth로 사용하지 않는다.

## 4. Execution Workflow

1. 현재 Revision의 Mutant와 Test를 이전 Revision과 매핑한다.
2. Coverage 기반으로 불필요한 Mutant-Test Pair를 제거한다.
3. Test Prioritization Agent가 실행 순서를 결정한다.
4. Execution Decision Agent가 처리 방식을 결정한다.
   - EXECUTE: 실제 Test 실행
   - REUSE: 이전 결과 재사용
   - PREDICT: LLM 기반 결과 예측
   - SKIP: 불필요한 실행 제거
5. Prediction에 추가 정보가 필요하면 Context Agent를 호출한다.
6. 예측 신뢰도가 낮으면 실제 Test를 실행한다.
7. Reflection Agent가 필요한 사례를 분석한다.
8. 결과와 Feedback을 History에 저장한다.
9. 이후 Revision의 Decision, Prediction, Prioritization에 반영한다.

Partial Mutation Testing에서는 Mutant의 Kill이 확인되면
해당 Mutant에 대한 나머지 Test Execution을 중단한다.

## 5. Optimization Strategy

- Rule-based Filtering: Coverage 및 명확한 재사용 조건 처리
- Lightweight Decision: 빠른 Execution Decision 및 Prioritization
- Selective Reasoning: 복잡한 사례에만 LLM Reasoning 적용
- Selective Reflection: 정보 가치가 높은 사례만 분석
- Context Caching: 중복 Context 수집 및 분석 방지
- Batch Processing: 유사한 Mutant-Test Pair 일괄 처리
- Parallel Processing: 독립적인 Execution 및 Prediction 병렬 처리
- History Reuse: 이전 실행 결과와 분석 정보 재사용
- Early Termination: Kill 확인 시 나머지 Test 실행 중단

LLM 호출 비용이 실제 Test 실행 비용보다 크다면
Prediction 대신 실제 Test를 실행한다.

## 6. Feedback Strategy

History가 누적될수록 다음 항목을 개선한다.

- Execution Decision Accuracy
- Result Prediction Accuracy
- Test Prioritization Effectiveness
- Result Reusability
- LLM Invocation Efficiency

Feedback은 History Retrieval 및 Decision Model의
주기적인 업데이트에 활용한다.

## 7. Evaluation Metrics

- Total Mutation Testing Time
- Mutant-Test Execution 
- Mutation Score Difference
- Kill / Not Kill Prediction Accuracy
- Result Reuse Accuracy
- LLM Invocation Count
- LLM Inference Time / Token Cost
- Agent Analysis Overhead



## 9. Design Principle

가능하면 재사용하고,
명확하면 Decision Model로 판단하고,
복잡하면 LLM으로 추론하고,
불확실하거나 실행이 더 저렴하면 실제 실행한다.

최종 목적은 단순히 Test Execution 횟수를 줄이는 것이 아니라,
Mutation Testing 결과의 정확성을 최대한 유지하면서
AI Overhead를 포함한 전체 수행 시간을 최소화하는 것이다.