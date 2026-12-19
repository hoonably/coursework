# Semantic feature extraction pipeline

이 모듈은 커밋이 바꾸려는 동작과 개별 mutant가 그 동작에 미치는 영향을 LLM으로 분석한다. 구조화된 결과는 one-hot feature로 변환해 기존 정적 feature에 추가하고, rationale과 소스 근거는 검토용으로 보관한다. [파이프라인 구현](pipeline.py) · [프롬프트와 응답 스키마](semantics.py)

## 입력과 처리 흐름

```mermaid
flowchart LR
    A["역사 커밋 메시지와 diff"] --> B["Commit Intent Agent"]
    C["mutant 편집과 주변 소스"] --> D["Mutant Semantics Agent"]
    B --> D
    D --> E{"추가 근거 요청이 유효한가?"}
    E -->|예| F["같은 Git 리비전에서 소스 범위를 읽어 한 번 재분석"]
    E -->|아니오| G["근거 위치 검증과 feature 인코딩"]
    F --> G
    G --> H["정적 feature에 합쳐 XGBoost 학습"]
    G --> I["rationale과 소스 근거 저장"]
```

1. **입력 검증.** `dataset/commits.json`의 커밋을 정렬하고, `dataset/<id>.jsonl`의 mutant 데이터와 `sites/<id>.jsonl`의 편집 정보를 같은 행 순서와 ID로 맞춘다. 원본 코드 조각이 지정된 커밋과 소스 위치에서 확인되는지 검사한다. MART mutant의 경우 `original`은 C 소스의 기준 코드, `replacement`는 LLVM IR diff다. MART 연산자와 함수 이름도 함께 전달한다.
2. **Commit Intent Agent.** 커밋 메시지와 첫 번째 부모 기준 production-source diff를 읽어 커밋당 한 번 분석한다. 결과에는 변경 분류 `change_kind`, 관찰 대상 `behavior_target`, 변경 의도 `intent`, 발동 조건 `trigger`, 기대 동작 `expected_behavior`, 그리고 `rationale`이 포함된다. 이 요약을 같은 커밋의 mutant 분석에 재사용한다.
3. **Mutant Semantics Agent.** 커밋 요약, mutant 편집, 변이 시작 줄 전후 12줄과 편집 범위를 읽는다. 같은 입력이나 상태에서 변이가 어떤 데이터 또는 제어 흐름을 통해 관찰 가능한 동작에 영향을 미치는지 판단하고, feature 5개와 짧은 rationale, 근거 위치를 반환한다.
4. **추가 문맥 조회.** 모델이 `extra_context`로 파일 경로와 줄 번호를 요청하면 같은 Git 리비전의 허용된 소스 경로에서 그 위치 전후 55줄을 읽는다. 유효하고 최초 범위와 다른 문맥을 확보한 경우에 한해 최초 문맥에 추가하여 같은 에이전트로 한 번 더 분석한다. 기본 소스 범위는 `src`이며, `--no-followup`으로 추가 호출을 끌 수 있다.
5. **근거 검증과 인코딩.** 전달한 문맥에 실제로 포함된 파일·줄 위치만 최대 3개까지 유지한다. 관찰 지점까지의 경로를 주장해도 서로 다른 유효 위치가 2개 미만이면 근거 수준을 낮춘다. 유효 근거가 없거나 최종 응답이 여전히 추가 문맥을 요청하면, 근거 수준을 제외한 mutant feature를 `unknown`으로 기록한다.

두 단계 모두 OpenAI Responses API의 `gpt-6.1-terra`와 reasoning effort `low`를 사용한다. 응답은 strict JSON Schema로 요청하고 로컬에서 다시 검증한다. LLM 입력은 커밋과 소스 증거로 구성하며, relevance 라벨, kill 목록, 결함 검출 테스트 ID는 로컬 학습·평가에서만 사용한다.

## 학습 feature

| Feature | 모델이 판단하는 내용 | 허용 값 |
|---|---|---|
| `change_intent_alignment` | 커밋 의도와 mutant 동작의 관계 | `direct_violation`, `indirect_impact`, `no_evidence_of_impact`, `unknown` |
| `impact_propagation_path` | 변이의 영향이 전달되는 경로 | `data_flow`, `control_flow`, `both`, `not_applicable`, `unknown` |
| `trigger_condition_overlap` | 커밋의 발동 조건과 변이 영향이 나타나는 조건의 겹침 | `same`, `partial_overlap`, `disjoint`, `unknown` |
| `observable_effect_type` | 영향이 드러나는 관찰 지점 | `return_value`, `output`, `exit_status`, `side_effect`, `none_observed`, `unknown` |
| `code_evidence_level` | 코드 위치에서 관찰 지점까지 확인 가능한 근거 수준 | `none`, `code_location_only`, `path_to_observable_effect` |

커밋 feature 2개와 mutant feature 5개를 각각 `llm_commit_*`과 `llm_mutant_*` 컬럼으로 one-hot 인코딩한다. 예를 들어 `direct_violation`이면 `llm_mutant_change_intent_alignment__direct_violation`이 1이 된다. Rationale과 위치 정보는 별도로 저장한다. 평가 리포트에는 Random, 정적 XGBoost, 정적 feature에 커밋·mutant feature를 합친 XGBoost 비교가 들어간다. 커밋 요약 feature만 추가한 XGBoost도 별도로 평가한다.

## 실행과 산출물

아래 명령은 `src`에서 실행한다. `preflight`는 입력을 검증하고 비용을 추정한다. `extract`만 API를 호출하며, `train`은 캐시를 읽어 로컬에서 학습과 평가를 수행한다.

```powershell
$pilot = "ours/dataset_construction/corebench/prepared/pilot-4x49"
$dataArgs = @("--dataset", "$pilot/dataset", "--sites", "$pilot/sites")
python -B ours/llm_pipeline.py preflight @dataArgs
python -B ours/llm_pipeline.py extract @dataArgs --max-usd 1.50
python -B ours/llm_pipeline.py train @dataArgs --output ours/.llm-work/pilot-4x49-adaptive --budget 10 --repeats 100
```

- [API 요청·응답 원문](../.llm-work/analysis.api-log.jsonl)에 호출 ID, 요청 본문, HTTP 상태, 제공자 요청 ID, 응답 본문을 기록한다. HTTP 오류 응답도 저장한다. 인증 헤더와 키는 로그에서 제외한다.
- [분석 캐시](../.llm-work/analysis.sqlite3)는 요청 내용의 해시로 분석 결과와 사용량을 저장한다. 같은 입력과 옵션으로 재개하면 완료된 분석을 재사용한다. `--no-followup`을 사용하면 추출과 학습에 같은 옵션을 적용한다.
- [Rationale과 근거](../.llm-work/pilot-4x49-adaptive/rationales)는 커밋별 `<id>-intent.json`과 mutant별 `<id>.jsonl`에 저장한다. 증강 학습 데이터는 `full/`, 커밋 feature만 추가한 데이터는 `commit_only/`에 저장한다.
- [비교 리포트](../.llm-work/pilot-4x49-adaptive/comparison.json)는 동일한 선택 예산에서 Precision@10, Recall@10, 결함 검출 APFD 중앙값을 기록한다.

## CoREBench 파일럿 기록

실제 커밋 4개와 mutant 196개를 분석했다. API 호출 354건은 커밋 요약 4건, 최초 mutant 분석 196건, 추가 문맥 조회 154건으로 구성됐고, 토큰 사용량 기준 비용은 약 $1.275였다. 과거 커밋 3개로 학습·검증하고 최신 커밋 `3786fb6d`에서 평가했다.

| 방법 | Precision@10 | Recall@10 | 결함 검출 APFD 중앙값 |
|---|---:|---:|---:|
| Random | 9.9% | 19.8% | 0.0% |
| XGBoost (정적 feature) | 10.0% | 20.0% | 0.0% |
| XGBoost + LLM semantic features | 30.0% | 60.0% | 35.0% |
