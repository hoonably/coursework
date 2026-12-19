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

### 구현

`dataset/`에서 Commons IO 원본과 테스트를 준비한다. `pipeline/`은 의사결정, 컨텍스트, 모델 호출, 이력, 평가를 모듈로 분리했다. ReMT와 같은 작업자 수를 사용하고 실제 테스트 실행과 모델 대기를 각각 계측한다.

## Setting

### 구현

Python 3.10+ 및 JDK 17+에서 `python run.py`로 partial, `python run.py --full`로 full을 실행한다. JDK 경로는 `JAVA_HOME` 또는 `--jdk`로 지정한다. 현재 실행의 기본 시간 예산은 175초다. 상세 결과는 `results/partial.json`과 `results/full.json`에 저장한다.

### Dataset
commons-io (http://arxiv.org/pdf/2112.14566 참고)

https://mutationtesting-user.github.io/evolve-mutation.github.io/

커밋수 적당히 pilot 용도로(실험 한번돌릴때 3분 넘지 않도록)

#### 구현

`c0eb48f7`(ReaderInputStream), `24df623e`(CharSequenceInputStream)와 각 부모 커밋을 사용한다. 원본 Java 소스와 upstream JUnit 메서드 11개를 가져와 직접 컴파일한다. 클래스마다 반환값 변이체 100종씩 생성해 총 200종을 평가한다. 부모 커밋까지 합하면 400개 변이체–리비전 조합이다. 테스트의 난수 시드를 고정하고, 대상 클래스가 사용하는 `IOUtils.EOF` 상수만 원본에서 추출해 빌드 범위를 줄였다. 변이체의 kill 라벨은 실행으로 얻는다. [연구의 공개 통계](https://github.com/Ojda22/study_I/blob/master/data/statistics.csv)

`--commits 10 --mutants 500 --full`은 두 클래스에서 역사 순서로 고른 스냅샷 5개씩과 변이체 250종씩을 사용한다. 인접한 실험 스냅샷 간에 저장된 이력을 이어간다. 이전 Java 소스에서 스트림 종료값을 리터럴이나 클래스 상수로 표시한 경우에도 원본 표현에 맞춰 변이 계측을 적용한다. 원본 테스트는 클래스별로 선별한 JUnit 메서드이며, Full은 그 테스트 집합에서 kill 이후에도 대상 pair를 평가한다.

`--commits 10 --revision-set followup --mutants-per-commit 500 --full`은 첫 실험과 겹치지 않는 Commons IO 스냅샷 10개를 사용한다. 클래스마다 날짜순으로 스냅샷 5개를 고르고, 250종에 바이트 XOR 및 마스크 변이 250종을 더해 커밋마다 500종을 구성한다. 원본 테스트에 선언된 JUnit 4 또는 JUnit Jupiter 엔진으로 각 메서드를 실행한다.

같은 커밋과 변이체를 Partial로 비교하려면 `--full`을 빼고 `--no-prioritization`을 설정한다. 세 비교군이 데이터셋의 테스트 순서를 그대로 따르며, 확인된 kill 이후에는 해당 변이체의 남은 테스트를 실행하지 않는다.

### baseline
- 그냥 mutation testing
- ReMT

#### 구현

Raw는 모든 테스트를 실행 대상으로 두며 partial에서 첫 kill에 멈춘다. ReMT 비교군은 같은 CFG 반환 지점과 테스트를 매핑하고, 변경된 `read()` 메서드가 원본 및 이전 변이 실행에서 방문되지 않았음을 확인해 재사용한다. 이 변경 도달성 검사는 선정된 두 커밋에 맞춘 보수적인 ReMT 구현이다. 일반 Java 프로그램의 interprocedural CFG 기반 ReMT 재현은 범위 밖이다.

### Partial / Full Mutation Testing
Partial mutaiton testing
where a mutant is only run until it is killed

#### 구현

기본 partial은 실제 kill 또는 출처가 검증된 재사용 kill에만 멈춘다. 예측 kill은 잠정 결과로 기록한다. Full은 전체 pair를 처리하며 우선순위 정렬과 조기 종료를 생략한다.

### Model
gpt-6.1-terra (reasoning low or logit prob)

#### 구현

`gpt-6.1-terra`와 low reasoning을 사용한다. 기본 실행은 오프라인이다. `python run.py --quote-api`는 API 호출 없이 200종 Partial 견적 $1.37을 표시한다. `python run.py --mutants 100 --quote-api`는 클래스당 50종의 Partial 견적 $1.02를 표시한다. 금액과 모드를 승인받은 뒤 승인값을 `--api-approved-usd`로 전달한다. [GPT-6.1 Terra Standard 가격](https://openai.com/index/introducing-gpt-6-1-terra/)

`--model qwen3-8b`는 Qwen3-8B Q4_K_M GGUF를 로컬 llama.cpp에서 실행한다. `--llama-server`와 `--gguf`로 실행 파일과 가중치를 지정하고, Windows에서 WSL 빌드를 사용할 때는 `--wsl-distro` 및 필요 시 `--llama-library-path`를 지정한다. 모델은 시작 시 한 번 로드하며 벤치마크 시간은 로딩 완료 후부터 센다. 로컬 추론 비용은 $0이다. [Qwen의 공식 GGUF](https://huggingface.co/Qwen/Qwen3-8B-GGUF)

## 2. Agent Architecture

### 구현

다섯 에이전트의 모델 호출은 `pipeline/reasoning.py`에 있다. `pipeline/policy.py`가 Decision과 Prioritization 요청을 배치로 분할하고, `pipeline/agents.py`가 허용 행동 확인과 컨텍스트 후보 수집을 담당한다. 로그는 LLM 선택과 오프라인 대체 처리를 구분한다.

로컬 Qwen의 Decision, Prioritization, Prediction, Context는 선택지당 문자 토큰의 확률을 읽고 한 토큰만 생성한다. 확정된 행동과 실행 후보가 한 개 이하인 테스트 순서는 추론을 생략한다. Reflection은 RIP와 피드백을 텍스트로 기록한다. 기존 OpenAI 경로는 JSON 텍스트 출력을 사용한다.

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

#### 구현

Partial에서는 이전 실제 kill, RIP, 현재 커버리지, 감염 횟수와 실행 시간을 LLM에 보내 테스트 순서를 받는다. 출처가 검증된 재사용 kill을 우선 확인한다. Full에서는 요청하지 않는다.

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

#### 구현

승인된 실행에서는 2,200개 mutant–test pair 전부를 Decision LLM에 배치로 보낸다. 동일 테스트와 동일 반환 지점·연산자·상대 위치의 실제 이력, 동치 리팩터링 검사, 커버리지로 허용 행동을 제한한다. 모델 지연이 예상 테스트 시간보다 낮을 때 Prediction을 후보에 포함한다.

현재 실행의 기본값은 `--prediction-threshold 0.2`다. 커버리지·감염·재사용 판정을 거친 쌍에서, 이전 관측 또는 원본 테스트로 추정한 JUnit 실행 시간이 200ms를 초과하고 예측 호출이 가능하면 `PREDICT`로 분기한다. 이 기준은 이후 Qwen 요청 시간이 측정되어도 고정한다. DistilBERT는 선택지가 둘 이상인 쌍에 사용하므로 이 기준을 적용할 때 기존 체크포인트를 그대로 사용한다.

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

#### 구현

테스트·변이 메서드, diff, 유사 관측 이력을 묶어 JSON으로 예측한다. 모델이 요청하면 컨텍스트를 한 차례 보충한다. 신뢰도가 낮거나 응답이 잘못되면 실제 실행으로 돌아가며, 일부 고신뢰 예측도 실제 실행으로 검증한다. 예측 수락·폴백·조기 종료 처리는 모의 응답 테스트로 검증했다. 라이브 재시도에서는 Reflection API가 응답했고, Prediction API는 호출하지 않았다.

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

#### 구현

Decision 또는 Prediction이 추가 코드 정보를 요청하면, 저장소에서 메서드·필드·호출 이름과 diff 후보를 모은다. Context LLM이 제공된 소스 후보 중 필요한 메서드를 선택하며 결과를 캐시한다.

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

#### 구현

Raw는 각 revision 후 실제 RIP를 반영한다. AI-ReMT는 `--reflect-every` 실행 수를 넘기면 revision 경계에서 신규·오류·불확실 사례를 선별한다. 승인된 모델 Reflection은 별도 작업자로 실행되며, 완료된 피드백은 다음 revision이 사용할 수 있다. 실제 변이 실행이 없는 revision에는 새 관측 기반 Reflection이 생기지 않는다.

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

### 구현

`pipeline/history.py`가 실행, 재사용, 예측, 추론으로 처리한 skip과 실행 출처를 각각 저장한다. 실행 중 revision 간 이력을 공유하고, 종료 시 commit diff·RIP·피드백과 함께 JSON에 남긴다. 비교 실행은 매번 빈 이력에서 시작한다.

매 실행마다 `ai_runs/<실행 ID>/events.jsonl`과 `report.json`을 생성한다. 최초 판단, 최종 pair 결과, JUnit 실행과 평가, API 요청 본문과 응답을 기록한다. API 인증 헤더는 저장하지 않는다. `agent_activity`는 전략별 에이전트 발동 횟수와 실제 API 요청 횟수를 구분한다.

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

### 구현

변이 위치와 테스트를 매핑한 뒤 커버리지·동치 규칙·실행 비용에 따라 처리한다. 독립적인 JUnit 실행은 동시 처리한다. 타임아웃이나 실행기 오류는 미확정으로 남겨 score 범위에 반영한다. 평가를 위한 추가 JUnit 실행은 별도 계측하며 이후 의사결정 이력에는 넣지 않는다.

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

### 구현

Return probe에서 도달과 감염을 한 번에 계측한다. 예측을 배치 처리하고, 컨텍스트와 모델 결과를 메모리 캐시한다. 모델 지연 관측 후 다음 호출 직전 비용 판단을 갱신한다. Reflection 대기와 JVM 실행 시간을 따로 기록한다.

## 6. Feedback Strategy

History가 누적될수록 다음 항목을 개선한다.

- Execution Decision Accuracy
- Result Prediction Accuracy
- Test Prioritization Effectiveness
- Result Reusability
- LLM Invocation Efficiency

Feedback은 History Retrieval 및 Decision Model의
주기적인 업데이트에 활용한다.

### 구현

관측된 kill·infection과 실행 시간으로 다음 revision의 우선순위를 계산한다. 유사 이력과 피드백을 다음 프롬프트에 전달하고 최근 고신뢰 감사 예측이 틀렸으면 신뢰도 기준을 높인다.

Decision 경량화는 `training/distill_decision.py`로 Qwen3-8B의 행동 라벨을 수집하고, `training/train_distilbert.py`로 고정된 DistilBERT 인코더 위의 분류 헤드를 학습한다. 모델은 변이·테스트 설명과 커버리지, 이력, 예상 비용 등의 수치 특징을 함께 사용한다. 커버리지나 재사용 조건으로 행동이 하나로 정해진 pair는 분류할 필요가 없으며, 분류기의 출력도 현재 pair의 허용 행동으로 제한한다.

클래스별 학습 수를 동일하게 샘플링하고, 한 시나리오 전체를 빼는 방식으로 검증한다. 실측 사례와 비용·감사 이력을 바꾼 가상 사례의 결과는 분리한다. Qwen 행동은 모방의 기준 라벨이며, 변이체 kill 여부는 별도 JUnit 실행으로 확인한다. 저장된 헤드는 `--decision-student models/decision_distilbert.json`으로 선택할 수 있다. 실행기는 DistilBERT를 실험 시작 전에 한 번 로드하고 실험 전반에 걸쳐 재사용한다. WSL에서는 `--student-wsl-distro`, `--student-python`, `--student-base`로 런타임과 로컬 가중치를 지정한다.

Qwen 라벨 432건의 분포는 EXECUTE 198건, REUSE 126건, PREDICT 108건이다. 실측 144건에는 REUSE 126건과 EXECUTE 18건이 있었다. 가상 288건에는 EXECUTE 180건과 PREDICT 108건이 있었다. 각 행동 108건을 학습에 쓰고 원본에서 적게 나타난 실측 EXECUTE를 모두 보존했다. 두 시나리오를 번갈아 제외한 검증의 합산 일치율은 실측 129/144(89.6%), 가상 231/288(80.2%)이다. 실측 EXECUTE 재현율은 9/18(50.0%)이며, PREDICT는 가상 사례에서만 검증했다. 가중치 설정은 이 두 시나리오의 검증 결과를 보고 수정했으므로 이 수치는 외부 검증 결과와 구분한다.

## 7. Evaluation Metrics

- Total Mutation Testing Time
- Mutant-Test Execution 
- Mutation Score Difference
- Kill / Not Kill Prediction Accuracy
- Result Reuse Accuracy
- LLM Invocation Count
- LLM Inference Time / Token Cost
- Agent Analysis Overhead

### 구현

변경 커밋 두 개 합산, 작업자 4개, 오프라인 실행 결과다. 부모 커밋 두 개를 포함하면 총 네 커밋을 실행한다.

| 모드 | 방법 | 벽시계 시간 | 실제 JUnit 실행 | Kill rate |
| --- | --- | ---: | ---: | ---: |
| Partial | Raw | 1.515초 | 460 | 200/200 (100%) |
| Partial | ReMT | 0.574초 | 117 | 200/200 (100%) |
| Partial | AI-ReMT | 0.321초 | 0 | 200/200 (100%) |
| Full | Raw | 2.978초 | 1,100 | 200/200 (100%) |
| Full | ReMT | 1.006초 | 291 | 200/200 (100%) |
| Full | AI-ReMT | 0.283초 | 0 | 200/200 (100%) |

ReMT와 AI-ReMT 시간에는 공통 준비와 원본 커버리지 계측을 포함했다. Raw 시간에는 변이 테스트 실행을 포함했다. Kill rate는 kill된 변이체 수를 전체 변이체 수로 나눈다. AI-ReMT 재사용 정확도는 partial 200/200, full 413/413이었다. 부모 커밋과 독립 결과 검증을 포함한 전체 실행은 각각 5.51초와 9.74초였다.

이전 10종 pilot의 Raw Reflection API 호출은 입력 1,857토큰, 출력 415토큰, 8.282초, 비용 $0.003932였다. 200종 구성은 오프라인 JUnit과 모의 모델 응답으로 검증했다.

100종 라이브 Partial 실험은 87.56초에 완료했다. 변경 커밋에서 Raw 1.300초·221회, ReMT 1.940초·51회, AI-ReMT 43.253초·0회를 기록했다. 세 방법 모두 100종을 kill했다. AI-ReMT 시간에는 Decision 및 Prioritization의 API 대기가 포함됐고, 이번 라이브에서는 ReMT보다 느렸다.

API 요청 29회 중 Decision 12회, Prioritization 12회, Reflection 5회였다. Decision의 요청당 제한은 12초로, 5회 타임아웃이 발생했다. Decision은 520개 pair에 모델 판단을 적용하고 580개 pair를 로컬 대체 경로로 처리했다. Prediction과 Context는 호출 조건을 충족한 사례가 없었다. 사용량을 수신한 응답의 합산 비용은 $0.090728이며 타임아웃 요청의 청구액은 보고서에서 확인할 수 없다. 상세 결과는 `results/live-partial-100.json`과 해당 `ai_runs/`의 이벤트 로그에 있다.

같은 100종을 로컬 Qwen으로 실행한 결과, 로딩 2.21초, 로딩 완료 후 실험 32.74초, 전체 35.29초가 걸렸다. 변경 커밋 결과는 Raw 1.340초·221회, ReMT 0.615초·51회, AI-ReMT 12.306초·0회이며 모두 100/100을 kill했다. Decision 확률 배치 6회, Prioritization 9회, Reflection 텍스트 배치 6회가 성공했다. Prediction·Context는 이 실험에서 발동 조건을 충족하지 않았고, 모의 점수 응답으로 처리 경로를 검증했다. 상세 결과는 `results/qwen3-8b-partial-100.json`에 있다.

동일한 100종 Partial 조건에서 Decision 모델만 비교한 재실험은 변경 커밋의 Decision 시간이 Qwen 11.983초, DistilBERT 1.264초였다. 같은 구간의 AI-ReMT 전체 시간은 15.247초에서 2.899초로 줄었으며, JUnit 28회에서 1회, kill rate는 모두 100/100이었다. DistilBERT 실행의 ReMT 비교군은 0.575초였다. Qwen Decision은 6회에서 0회로 줄었으며, 다른 에이전트에는 기존의 로컬 Qwen을 유지했다. 결과는 `results/qwen3-teacher-control-partial-100.json`과 `results/qwen3-distilbert-balanced-partial-100.json`에 있다.

10개 스냅샷과 500종을 사용한 Full 실험은 66.34초에 끝났다. 총 2,500개 변이체–리비전 중 1,939개(77.56%)를 세 방법이 동일하게 kill했다. Raw는 26.195초와 JUnit 13,750회, ReMT는 13.072초와 5,267회, AI-ReMT는 21.875초와 3,409회였다. ReMT와 AI-ReMT 시간은 공통 준비 및 원본 커버리지 계측을 포함한다. 전체 DistilBERT Decision 처리 시간은 12.405초였으며, Test Prioritization은 0회였다. 로컬 Qwen Reflection은 16회 성공했고 유료 API 비용은 $0이었다. 상세 결과는 `results/full-10commits-500mutants.json`에 있다.

앞 실험과 겹치지 않는 커밋 10개에서 커밋당 500종을 사용한 Full 실험은 201.76초에 끝났다. 5,000개 변이체–리비전 중 세 방법 모두 4,440개(88.8%)를 kill했다. 세 방법의 비교 구간만 합하면 Raw 99.204초·27,500회, ReMT 45.065초·12,185회, AI-ReMT 41.325초·10,597회였다. 공통 준비를 더한 ReMT와 AI-ReMT는 각각 47.619초와 43.879초였다. 우선순위와 DistilBERT 추론은 0회였다. `401d1734`에서 Qwen Prediction 6회가 16쌍에 대해 Raw와 일치했고, 그중 3쌍은 JUnit 실행을 생략했다. 한 변이체의 kill은 AI-ReMT의 예측 결과에 의존했으며 Raw에서 확인됐다. Reflection은 별도 작업에서 18회 실행했고, 양쪽의 유료 API 비용은 $0이었다. 결과는 `results/full-followup-10commits-500-per-commit.json`에 있다.

같은 스냅샷과 5,000개 변이체–리비전을 사용한 Partial 실험은 테스트 우선순위를 끈 상태로 112.35초에 끝났다. 비교 구간에서 Raw는 54.431초·15,720회, ReMT는 22.386초·5,860회, AI-ReMT는 17.390초·4,438회였으며 모두 4,440개(88.8%)를 kill했다. 로컬 Qwen Prediction은 6회·4.192초였고, 예측한 17쌍이 Raw 결과와 일치했다. 이 중 7쌍은 AI-ReMT에서 실제 실행을 생략했다. 해당 17쌍의 Partial Raw JUnit 시간 합계는 0.289초였다. 가장 느린 Raw JUnit 한 쌍은 0.228초였고, 가장 느린 Prediction 배치 한 요청은 3쌍에 0.841초였다. Reflection은 백그라운드에서 18회 실행했고 유료 API 비용은 $0이었다. 결과는 `results/partial-followup-10commits-500-per-commit.json`에 있다.

## 9. Design Principle

가능하면 재사용하고,
명확하면 Decision Model로 판단하고,
복잡하면 LLM으로 추론하고,
불확실하거나 실행이 더 저렴하면 실제 실행한다.

최종 목적은 단순히 Test Execution 횟수를 줄이는 것이 아니라,
Mutation Testing 결과의 정확성을 최대한 유지하면서
AI Overhead를 포함한 전체 수행 시간을 최소화하는 것이다.

### 구현

속도 비교에 공통 준비 비용을 포함하고, 전체 실험 시간과 평가 비용을 별도로 제공한다. 이 pilot의 속도 개선은 두 변경에 적용된 동치 규칙과 결과 재사용에서 왔다. 다른 리팩터링에 같은 속도 향상이 발생하는지는 추가 실험이 필요하다.

재현 명령

```powershell
python run.py
python run.py --full
python -m unittest discover -s tests -v
python run.py --quote-api
```
