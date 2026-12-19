# Closed-loop proposal comparison

Each model ranks the same 4,007 candidates across 50 commits, chooses up to 20 mutants per commit, and schedules a quarter of the known parent tests for each chosen mutant, rounded up. Coreutils uses its configured historical C builds. Commons CSV and Commons CLI build the corresponding Java revisions and run their tests. The feedback agent sees only observations from those scheduled mutant runs, together with parent observations and the current unmutated program's output. Within each project the next commit receives up to three strictly earlier summaries from its own model and condition. The model receives no labels or current mutant test outcomes before locking its choices.

The paired control is the archived rolling/full pipeline in [the original proposal experiment](../proposal-50/README.md). The new condition adds the compiler-derived parent and child path to each original selection and test-filter card. Both use the same models, prompts, ordering, batching rules, group diversification and review budgets. The selected mutants, tests and later feedback can consequently differ between the two arms. The difference estimates the effect of enabling graph context for the whole pipeline. It cannot identify the independent effects of the selector and the filter. A detection counts only if a native rerun reproduces a confirmed witness from the frozen reference.

## Reproduction

### Replay the published native results on CPU

Use a POSIX shell, Git, and Python 3.12+. The replay reads the bundled observations and saved model responses.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r src/history_selection/requirements.txt "xgboost-cpu==3.1.2" "scikit-learn==1.7.2"
python datasets/setup_50.py
python src/ours/graph_context/native_report.py report
```

On macOS use `xgboost==3.1.2` in place of `xgboost-cpu`.

### Run the pipeline again

Run from the repository root after setting up the portable 50-commit dataset, historical native builds and both model runtimes. Prepare the graph evidence as described in [the graph protocol](protocol.md). The old experiment output is reusable from its archived receipts on the experiment host. The final report command needs the portable dataset, source histories and published archives, and makes no model calls.

```bash
PY=.local/datasets/mutation-selection/model-env/bin/python
"$PY" src/ours/graph_context/native_run.py prepare
"$PY" src/ours/graph_context/native_launch.py sol
"$PY" src/ours/graph_context/native_launch.py qwen8
"$PY" src/ours/graph_context/native_report.py archive
"$PY" src/ours/graph_context/native_report.py report
```

The two launch commands may run concurrently. Qwen uses GPUs 0 and 1. In the recorded run, GPU 0 processed Coreutils and GPU 1 processed CSV followed by CLI. The launcher assigns remaining projects from a shared longest-first queue on subsequent runs, using archived per-project runtime and keeping each project chronological. Each project processes commits in chronological order and resumes from signed model receipts and locked execution schedules. Local output is under `.local/datasets/mutation-selection/graph-50-rolling-v1/`. A new invocation may reuse a completed native run only when its decision hash matches.

The shared archive includes complete rankings and schedules, individual model grades, signed input fingerprints, real execution outcomes and feedback. During report regeneration the packet builder reconstructs the selector, filter and feedback requests, checks their signatures, reruns the ranking and filter policies on the saved answers, and evaluates against frozen references. Reported time sums measured per-commit stages. The new context timer includes input integrity checks, graph loading and test-group construction. The historical context timer covered candidate cards and parent vectors. The result file identifies the common measured stages separately. Compiler preparation, initial model loading and study-wide orchestration are outside this sum. Sol usage follows its reported CLI counters. Rejected delivery attempts without a validated receipt are excluded from token totals. Stage clocks measure the invocation that completed each stage, including in-process retries. When a process is restarted, already signed answers are reused. The results separately count stages that reused receipts from a previous invocation and sum successful request durations. Parallel Sol requests overlap, so request-seconds and elapsed stage-seconds measure different quantities. Idle time between invocations is outside both totals.
