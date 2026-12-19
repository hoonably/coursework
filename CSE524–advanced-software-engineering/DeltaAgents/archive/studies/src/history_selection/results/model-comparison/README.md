# 모델 크기와 코드 특화 학습이 mutant 선택에 미치는 영향

Qwen3-8B 결과가 모델 크기에 좌우되는지 확인하기 위해 같은 Qwen3 계열의 4B·32B를 비교했다. 코드 특화 모델로 Qwen3-Coder-30B-A3B-Instruct와 DeepSeek-Coder-6.7B-Instruct를 별도로 평가했다. Qwen3-Coder는 토큰당 일부 전문가를 활성화하는 MoE이므로 32B dense와의 차이에는 구조와 학습 방식의 영향도 있다.

## 결과

| 방법 | Coreutils 기존 / 새 입력 | Commons CSV 기존 / 새 입력 | 테스트 한 개 선택, 변경 있음 / 가림 (2건) |
|---|---:|---:|---:|
| 부모 kill 수 | 13 / 12 | 0 / 0 | — |
| 로컬 정적 특성 XGBoost | 6 / 7 | 1 / 0 | — |
| Qwen3-4B | 12 / 6 | 0 / 0 | 1 / 0 |
| Qwen3-8B | 14 / 7 | 0 / 0 | 2 / 1 |
| Qwen3-32B | 3 / 2 | 0 / 0 | 1 / 1 |
| Qwen3-Coder-30B-A3B-Instruct | 12 / 6 | 0 / 0 | 1 / 2 |
| DeepSeek-Coder-6.7B-Instruct | 4 / 2 | 0 / 0 | 1 / 1 |

같은 Qwen3에서 8B를 32B로 키웠을 때 Coreutils의 별도 입력 적중이 7개에서 2개로 감소했다. 부모 규칙은 12개를 찾았으며 이 중 9개는 하나의 cut 변경에서 나왔다. 이 결과는 같은 8B 피드백과 A/B 점수 기반 선택을 유지한 34개 커밋에 해당한다. 각 모델이 자체 피드백을 쌓거나 답변 전에 추론 과정을 생성할 때의 성능은 측정하지 않았다.

34개 커밋의 mutant 점수 계산에 걸린 GPU 작업시간 합은 Qwen3-4B 137초, Qwen3-8B 189초(기존 실행), Qwen3-32B 691초, Qwen3-Coder 197초, DeepSeek-Coder 197초였다. Qwen3 dense 세 크기의 입력 토큰 수는 각각 4,630,778개다. 다른 토크나이저는 같은 문자열을 다른 수의 토큰으로 분해한다. 시간에는 모델 로딩이나 native 빌드·테스트가 포함되지 않는다.

[커밋별 적중 및 보류](commits.csv) · [전체 집계와 비용](summary.json)

## 실험 설계

원래 34개 커밋에 저장한 이력 기반 선택기의 입력 문자열을 그대로 사용했다. 모든 모델이 동일한 후보 주변 코드, 코드 변경 내용, 부모 테스트 기록, 8B의 과거 실행에서 만들어진 피드백을 읽었다. 모델별 공식 채팅 형식에서 곧바로 답변 A/B의 점수 차를 구하고, 원래와 같은 그룹 배분·동점 처리·커밋별 예산으로 후보를 골랐다. 전체 입력을 해시로 비교하고 순위로부터 선택 목록을 재구성해 검증했다. 모델별 피드백 재생성, 테스트 필터링, 모델별 새 native 실행은 이 비교 범위 밖이다.

Coreutils 18개 변경에서는 2,765개 중 총 168개, Commons CSV 16개 수정에서는 699개 중 총 100개를 선택했다. 두 번의 실제 실행으로 만든 기존 관측과 별도 입력 관측을 재사용했다. 별도 입력도 같은 커밋에서 측정했다. 판정 보류는 별도 집계하며 표에는 확인된 적중 수만 싣는다. 비교의 첫 지표는 Coreutils 별도 입력에서 단순 부모 규칙을 앞서는지다. Java에서는 원래 입력에서 확인된 양성이 2개, 별도 상세 출력 관측에서는 1개다.

추가로 Coreutils의 동일한 18개 커밋에서 테스트 하나를 고르는 실험을 반복했다. 변경 후 원본이 처음 통과하는 기대값을 검사하는 테스트가 후보에 있던 두 사례에서 적중을 계산했다. 변경 설명과 코드를 가리고 같은 모델로 고른 결과도 보관했다.

## 재현

`src/history_selection/README.md`의 모델 실행 환경과 체크포인트를 준비한 뒤 다음 명령을 실행한다. 각 모델은 H200 한 장에서 BF16으로 실행했으며, 생각 과정 생성 없이 A/B 점수만 비교했다. 각 모델의 정확한 리비전은 실행 코드와 결과 파일에 고정했다.

```bash
python src/history_selection/robustness/model_size.py qwen4
python src/history_selection/robustness/model_size.py qwen32
python src/history_selection/robustness/model_size.py coder30
python src/history_selection/robustness/model_size.py deepseek7
python src/history_selection/robustness/model_size_report.py
```

[원래 8B 실험](../full-cohort/README.md) · [별도 Coreutils 입력과 커밋별 정답](../coreutils-holdout/README.md) · [예산별 선택과 입력 순서](../selection-robustness/README.md) · [채점 코드](../../robustness/model_size_report.py)

## API 결제 전 블라인드 예비 실험

[블라인드 입력 묶음](blind-pilot.zip)에는 Coreutils 18개 커밋별 파일이 하나씩 있다. 부모 이력 규칙과 Qwen3-8B가 기존 예산으로 고른 후보의 합집합 296개를 다시 순위화하는 과제다. 카드에는 변경 코드와 부모 실행 이력을 담았다. 방법명, 기존 모델 점수, 현재 버전의 실행 결과와 정답은 숨겼다. 코드 자체로 유틸리티를 식별할 수 있기 때문에 과거 풀이를 읽지 않은 새 대화에서 사용한다.

현재 결과를 보지 않은 평가자가 파일별로 지정된 개수만큼 ID를 고른 뒤, 각 응답의 JSON 객체를 하나로 합쳐 고정한다. `python src/history_selection/robustness/blind_pilot.py --submission answers.json`으로 채점한다. 과거와 같은 커밋·정답을 사용하므로 이미 설계에 영향을 준 자료의 재평가다. 후보별 A/B 점수를 사용한 본 실험과 달리, 이 예비 실험에서는 한 커밋에 속한 후보를 한꺼번에 보고 고른다. 결과는 이후의 유료 API 평가를 진행할지 판단하는 참고 자료다.

### Responses API로 같은 입력 실행

서버에서 첫 설정 시 `python src/history_selection/robustness/gpt_blind.py --setup-key`를 실행하고 숨김 입력창에 키를 넣는다. 키는 저장소 밖의 사용자 전용 파일 `~/.config/openai/api-key`에 저장된다. 실행기는 이 파일을 읽거나, 미리 설정된 `OPENAI_API_KEY` 환경변수를 사용한다.

```bash
python src/history_selection/robustness/gpt_blind.py
python src/history_selection/robustness/blind_pilot.py --submission src/history_selection/results/model-comparison/gpt-6.2-sol-blind/answers.json
```

GPT-6.2 Sol에 중간 추론 강도로 커밋별 독립 요청을 보낸다. 요청에는 카드와 선택 지시가 들어가고, 정답 관측은 전송하지 않는다. 후보 ID와 선택 개수를 검사한 응답은 저장해 같은 명령을 재실행할 때 재사용한다. 18개 선택을 저장한 뒤 기존 채점기로 적중을 계산한다.

### GPT-6.2 Sol 블라인드 결과

Coreutils 18개 변경에서 기존 두 방법이 제시한 후보 296개 중 커밋별 예산에 따라 총 168개를 선택했다. GPT-6.2 Sol은 커밋마다 독립 요청으로 후보를 읽었다. 선택에 쓰지 않은 별도 CLI 입력의 저장된 실행 결과로 세 방법을 채점했다.

| 방법 | 확인된 적중 / 선택 | 적중이 있는 커밋 | 판정 보류 |
|---|---:|---:|---:|
| 부모 kill 수 | 12 / 168 | 3 / 18 | 4 |
| GPT-6.2 Sol | 10 / 168 | 4 / 18 | 8 |
| Qwen3-8B | 7 / 168 | 3 / 18 | 10 |

부모 규칙과 비교하면 GPT는 `tail` #5에서 1개 더 찾았고 `cut` #12에서 3개 덜 찾았다. 나머지 16개 커밋은 적중 수가 같았다. Qwen3-8B와 비교하면 `seq` #9에서 1개, `cut` #12에서 2개 더 찾았다. 이 비교는 해당 후보 집합의 재순위에 해당한다. 전체 후보 2,765개에서 GPT가 직접 고르는 성능과 새 커밋에서의 성능은 별도 평가가 필요하다.

18건을 모두 수행했고 재시도는 0건이었다. 채점 전 API 실행에 약 100초가 걸렸다. API가 반환한 입력은 243,544토큰이며 기본 캐시 쓰기 241,672토큰과 캐시 읽기 0토큰을 포함한다. 출력은 추론을 포함해 13,099토큰이다. [공식 모델 단가](https://developers.openai.com/api/docs/models/gpt-6.2-sol)로 계산한 비용은 약 $0.74다.

[채점 결과](gpt-6.2-sol-blind/score.json) · [실행량](gpt-6.2-sol-blind/run.json) · [고정한 GPT 답안](gpt-6.2-sol-blind/answers.json)
