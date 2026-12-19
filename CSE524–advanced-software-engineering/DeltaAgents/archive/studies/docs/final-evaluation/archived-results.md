# Archived evaluations

[Full-cohort file-ranking results and frozen extension protocol](file-ranking-50/README.md)

## 이전 50커밋 평가

Coreutils 18커밋 · Commons CSV 16커밋 · Commons CLI 16커밋

후보 4,007개 · 확인된 관련 mutant 76개 · 9가지 방법

Recall@K는 각 커밋에서 상위 K개를 검토해 찾은 확인 양성의 비율이다. 곡선은 K=0부터 50까지 모든 정수에서 계산했다.

![누적 검토 예산별 Recall](recall.png)

| 방법 | Recall@5 | @10 | @20 | @50 | 입력 / 출력 토큰 |
|---|---:|---:|---:|---:|---:|
| Change-line distance | 13.2% | 21.1% | 26.3% | 59.2% | 0 / 0 |
| Static XGBoost | 6.6% | 13.2% | 19.7% | 56.6% | 0 / 0 |
| GPT-6.2 Sol (Low) + XGBoost | 9.2% | 17.1% | 25.0% | 61.8% | 6,807,102 / 151,369 |
| Qwen3-8B + XGBoost | 11.8% | 18.4% | 25.0% | 64.5% | 3,568,148 / 775,656 |
| GPT-6.2 Sol (Low) paired ±24 | 19.7% | 26.3% | 40.8% | 65.8% | 6,076,634 / 173,210 |
| Qwen3-4B | 6.6% | 15.8% | 25.0% | 57.9% | 3,370,026 / 63,961 |
| Qwen3-8B | 5.3% | 13.2% | 28.9% | 60.5% | 3,370,026 / 63,955 |
| Qwen3-Coder-30B-A3B | 7.9% | 15.8% | 25.0% | 59.2% | 3,369,254 / 63,955 |
| Qwen3-32B | 5.3% | 11.8% | 21.1% | 63.2% | 3,370,026 / 64,336 |

오른쪽 패널은 각 프로젝트의 마지막 4커밋을 합친 12커밋이며, 확인 양성은 20개다. XGBoost는 프로젝트별로 대상보다 이전 커밋의 관측만 사용한다. 직접 순위에는 전후 ±24줄을 사용했다. XGBoost에 넣는 GPT-6.2 Sol (Low)·Qwen 특성에는 각각 변경 후 ±24줄·±6줄을 사용했다. 공유 커밋 요약은 직접 순위의 토큰에 포함하지 않았다.
Commons CSV의 확인 양성은 2개이므로 후보 하나가 Recall을 50%p 바꾼다. 순위와 실행 시간은 세부 지표 JSON에 저장했다.

## 프로젝트별 그림

- [Coreutils · 18커밋 · 확인 양성 66개](recall-coreutils.png)
- [Commons CSV · 16커밋 · 확인 양성 2개](recall-commons-csv.png)
- [Commons CLI · 16커밋 · 확인 양성 8개](recall-commons-cli.png)
- [Qwen 4종의 직접 순위와 XGBoost 비교 · 전체 50커밋](qwen-xgboost.md)
- [컴파일러 경로를 추가한 50커밋 비교](graph-50/README.md)
- [프로젝트용 20커밋 비교와 확정 목록](project-20/README.md)
- [기존 국소 코드 Proposal 파이프라인 전체 50커밋 결과](proposal-50/README.md)
- [50커밋 실제 결함 탐지 APFD 재계산](#fault-replay)
- [Qwen3-8B 의미 특성 제거 및 XGBoost 스윕](qwen8b-ablation/cpu/README.md)
- [GPT-6.2 Sol (Low) 의미 특성 제거 및 XGBoost 스윕](sol-low-ablation/README.md)
- [XGBoost 앙상블과 제한된 LLM 검증](ensemble-verification/README.md)
- [이전 커밋 범위와 정적 특성 Ablation](history-static-ablation/README.md)
- [학습 없는 LLM 순위와 과거 실행 이력 · 개발 12커밋, 최종 비교 12커밋](history-prompts/README.md)
- [GPT-6.2 Sol (Low) 코드·RIP·부모 테스트 기록 순위 비교 · 전체 50커밋](sol-rip-50/README.md)

[방법·프로젝트별 세부 지표와 실행 기록](all-methods.json)

## GPT-6.2 Sol (Low) CLI 재현용 8커밋

이 실행기는 GPT-6.2 Sol (Low)의 직접 순위 설정을 대표 8커밋에서 재현한다. 위 표는 전체 50커밋 결과다.

Linux 또는 macOS에서 Python 3.10+와 Codex CLI가 필요하다. 기존 실행의 CLI는 `0.170.0`이었다. [설치 안내](https://learn.chatgpt.com/docs/codex/cli) · [ChatGPT 로그인](https://learn.chatgpt.com/docs/auth?surface=cli)

이 폴더에서 실행한다. SSH 환경에서 일반 로그인이 막히면 공식 문서의 기기 코드 로그인을 이용한다.

```sh
codex login
codex login status
python3 reproduce.py --audit
python3 reproduce.py --mode final --radius 24 --workers 6 --floor 5
```

- `--audit`은 입력 해시와 후보 집합을 확인한다. 모델 호출은 0회다.
- 마지막 명령은 개발에서 쓴 기존 요약, 전후 ±24줄, 24개 이하 후보 묶음, **GPT-6.2 Sol (Low)**, 6개 동시 워커로 최종 8커밋을 재실행한다. 이전 계정의 답안은 포함하지 않았다. API 키 없이 로그인한 계정의 Codex 한도를 쓴다.
- ±8·24·48줄을 모두 비교하려면 `--mode sweep`을 사용한다. 개발 9커밋에서 Top‑10, 적중 커밋 수, 관련 후보 역순위 순으로 고르고, 입력 토큰 수로 남은 동률을 푼 뒤 최종 8커밋에 적용한다. 종료나 한도 도달 후 같은 명령으로 이어서 돌릴 수 있다.
- 워커는 묶음마다 새 `codex exec` 세션을 빈 임시 디렉터리에서 시작한다. 제공하는 것은 커밋 요약과 전후 코드뿐이다. 메모리·웹·셸을 끄고, 도구 이벤트나 후보 누락·중복을 검사한다. 정답과 테스트 관측은 실행기 로컬에서 채점할 때만 사용한다. 각 커밋의 모든 후보를 합친 후 순위를 매긴다.
- Codex 서비스 응답은 재실행 때 달라질 수 있다. `--floor 5`는 계정 표시상 5% 이하에서 새 호출을 중지하며, 이미 시작한 호출은 끝날 수 있다. 산출물은 기본값 `.local/datasets/mutant-repro/`에 저장된다.

## Reproduce the earlier 50-commit studies

The cohort contains [18 GNU Coreutils commits](../../datasets/coreutils-18/manifest.json), [16 Commons CSV commits](../../datasets/commons-csv-16/manifest.json), and [16 Commons CLI commits](../../datasets/commons-cli-16/manifest.json). Across 4,007 candidate mutants, repeated executions confirmed 76 as commit-relevant.

With Git and Python 3.12+, unpack the bundled data and verify the archived 50-commit comparisons from the repository root. The first command creates `.local/datasets/mutation-selection/portable-50/`. The checks use saved model responses and executions.

```sh
python3 datasets/setup_50.py
python3 src/ours/graph_context/model_results.py --verify
python3 docs/final-evaluation/fixed-filter-50/audit_filter_receipts.py verify
```

To replay the graph pipeline’s native runs, use the archive and CPU dependencies in its [reproduction guide](../../docs/final-evaluation/graph-50/native-protocol.md).

<a id="xgboost-replay"></a>
<details>
<summary>Train XGBoost on the frozen 50 commits</summary>

Run from the repository root in a POSIX shell with Python 3.12+ after `git pull`. The exporter uses
the stored test observations, so mutant generation, native test execution, and
LLM calls are unnecessary.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r src/history_selection/requirements.txt "xgboost-cpu==3.1.2" "scikit-learn==1.7.2"
python datasets/setup_50.py

script=src/ours/qwen_sweep/frozen_xgb_50.py
out=.local/datasets/mutation-selection/xgb-input-50
python "$script" export
python "$script" score "$out/static" > "$out/static-results.json"
python "$script" score "$out/qwen8" > "$out/qwen8-results.json"
python "$script" score "$out/sol" > "$out/sol-results.json"
```

- `static/` contains the source-level MuDelta feature subset used by the 50-commit
  ablation. The four-commit MART pilot used LLVM features and its own mutant pool.
- `qwen8/` and `sol/` add seven cached categorical features from Qwen3-8B and
  GPT-6.2 Sol (Low), respectively. All three variants share the same commit and
  mutant IDs, observations, and static features. The committed
  [feature cache](../../datasets/cohort-50/llm-features.json.gz) stores the categorical
  values used in the completed 50-commit ablation, keyed by full commit SHA and
  mutant ID.
- Each variant has `commits.json` and one `<commit>.jsonl` per commit in the
  [MuDelta trainer's input format](../../src/ours/evaluation/mudelta.py).
  `sites/<commit>.jsonl` maps the same mutant IDs to source locations and operator
  replacements. `kills` contains tests with an agreed post-commit behavior
  difference, and `relevance_evidence` contains the paired-test witnesses from
  the frozen labels.

The scoring command calls the same XGBoost trainer and fits on strictly earlier
commits of the same project. Mutants with unresolved relevance (`null`) are skipped
during fitting and remain in the ranking. Validation is stratified by label
within the earlier data. If the minority class has a single example, the
trainer uses all labeled history for 100 boosting rounds. If history is empty
or has only one class, scoring uses change-line distance and records the fallback. The output includes all 50 rankings and
confirmed Recall@5/10/20/50 in aggregate and per project. Run this scoring
command for the 50-commit export because it uses a paired-test oracle. The
pilot's APFD command expects independently identified fault-revealing tests.

On macOS, install `xgboost==3.1.2` in place of `xgboost-cpu`.
Use `score --min-child-weight` or `score --patience` to change training settings.
To regenerate the JSONL, use `export --output <new-directory>`.

</details>

<a id="fault-replay"></a>
<details>
<summary>Score historical fault detection (APFD)</summary>


From the repository root, use Python 3.12+ with the Git-tracked
[fault observations and rankings](../../datasets/cohort-50/fault-apfd.json.gz).
The report can be reproduced before dataset setup and without XGBoost,
native tests, or LLM calls.

```sh
mkdir -p .local/datasets/mutation-selection
python3 datasets/score_fault_apfd.py --method all \
  > .local/datasets/mutation-selection/fault-apfd-results.json
```

To compare each XGBoost fit from the preceding section against change-line
distance, run the following after those fits. In each report, the supplied
ranking is reported as `custom_xgboost`.

```sh
out=.local/datasets/mutation-selection/xgb-input-50
for variant in static qwen8 sol; do
  python3 datasets/score_fault_apfd.py --method distance \
    --rankings "$out/$variant-results.json" > "$out/$variant-apfd.json"
done
```

The script checks the archive hashes, full commit SHAs, and a one-to-one
match of mutant IDs. It measures median APFD and detection rate at a
100-mutant budget using 100 test-selection repetitions per commit. Use
`all.methods` for the qualified-case results and `all.registered_cohort_bounds`
for the sensitivity bounds over all 50 commits. The `cases` entries record
the trigger, baseline observations, and exclusions.

Independent CoREBench or Defects4J triggers reproduced the fault on the
frozen revisions in 46 cases (Coreutils 15/18, Commons CSV 16/16, Commons
CLI 15/16). The remaining four have recorded exclusion reasons. The old
MART pilot uses different candidates and its own four-commit test results.

</details>

<details>
<summary>Run the original three-agent pipeline</summary>


The [runtime setup](../../src/history_selection/README.md#전체-실행) covers Python dependencies,
JDK 17, and the pinned CoREBenchx build environment for native tests. To validate
the reference labels and prepare the locked protocol without inference:

```sh
python -m pip install -r src/history_selection/requirements-model.txt
python src/ours/qwen_sweep/run_proposal_50.py prepare
```

For an actual run, repeat the following command for each project
(`coreutils-18`, `commons-csv-16`, and `commons-cli-expansion`) and each model
(`qwen8` and `sol`):

```sh
python src/ours/qwen_sweep/run_proposal_50.py run --model qwen8 --project coreutils-18
python src/ours/qwen_sweep/report_proposal_50.py --status
python src/ours/qwen_sweep/report_proposal_50.py
```

Qwen requires a CUDA-compatible vLLM environment and the pinned Qwen3-8B model
revision `b968826d9c46dd6066d109eabc6255188de91218` in the Hugging Face cache.
Select an available device with `CUDA_VISIBLE_DEVICES`.
The Sol worker uses a local Codex CLI logged in with `codex login`.
Each worker resumes from its case and request receipts. The
[completed 50-commit report](../../docs/final-evaluation/proposal-50/README.md)
contains the combined results for both models and all three projects.

The [earlier 34-commit study](../../src/history_selection/results/full-cohort/README.md)
reports initial selection, test reuse, runtime, and token counts.

</details>
