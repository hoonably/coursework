# Test schedules and native measurements

The final 20-commit cohort fixes the mutants and gives each one a quarter of its eligible tests. See the [report reproduction guide](../../../README.md) for the paper tables, both models, and both input ablations.

- `study.py prepare` builds model inputs from the patch and parent revision. `freeze` converts the grades to fixed schedules.
- `evaluate.py` executes and scores the schedules. `matched_controls.py` implements the matched controls; its corrected single-test overlap result is the published row.
- `model-grades.json.gz` and `matched-controls.json.gz` contain the graded requests. `native.json.gz` stores native observations. `timing.py` binds repeat timings to the original request keys.
- The [original protocol](protocol.md) and [matched-control protocol](matched-protocol.md) document the order in which measurements were collected.

Run `bash reproduction/run.sh main` from the repository root for CPU replay.

### Run fresh model judgments and native tests

Use a separate checkout for fresh measurements. The `freeze` and `report` stages write this checkout's bundled grades and native observations. Install the [native test environments](../../../../src/history_selection/README.md) and run `python datasets/setup_50.py --cohort 20` in that checkout. Run `study.py prepare` there to create the blind input queue. The CPU replay above uses the original grades instead.

From the repository root, set the following paths in each worker shell:

~~~sh
study=reproduction/main/project-20/test-reserve
work=.local/datasets/mutation-selection/test-reserve-20
workers=src/ours/qwen_sweep
~~~

- **Qwen3-8B.** Use the local Qwen runtime with vLLM and the pinned model revision. Run one worker in each of two GPU shells, setting `CUDA_VISIBLE_DEVICES` to one available device per shell. Both workers consume the same queue and append to the same output.
- **GPT-6.2 Sol (Low).** Use the signed-in Codex CLI and the Sol worker's Python environment with `jsonschema` installed. The worker starts eight isolated low-effort sessions and checks their outputs. The published run used Codex CLI 0.172.0.

~~~sh
# In each Qwen worker shell
python "$workers/history_prompt_worker.py" --input "$work/jobs.jsonl" --output "$work/qwen8.jsonl" --batch-size 8

# In the Sol worker shell
python "$workers/history_prompt_sol.py" --input "$work/jobs.jsonl" --output "$work/sol.jsonl" --workers 8
~~~

Once both outputs are complete, run the following in the native test environment. `freeze` checks each answer against its own prompt and fixes the schedules before any new test execution. Fresh judgments and timings can differ from the archived run.

~~~sh
python "$study/study.py" freeze
python "$study/evaluate.py" native
python "$study/evaluate.py" native-direct
python "$study/evaluate.py" native-individual
python "$study/evaluate.py" report
~~~

### Matched model and retrieval controls

The [matched-control protocol](matched-protocol.md) defines the text retrieval score, tokenizer, model packets and selector. The [matched rows](matched-results.json) store per-commit native outcomes, and the [receipts](matched-controls.json.gz) include both group graders’ prompt hashes, answers, and the completed native observations. The CPU reproduction command rebuilds all 153 group prompts and verifies both schedules on every commit. The per-mutant and shared-file schedules use different code context, scoring units and test descriptions. This comparison alone cannot attribute a difference to sharing, or to its cost.

For fresh measurements in the native environment, run the following from the repository root. The manifest and previously published arms must already be set up. The execution stages reuse validated local schedules. Use a separate checkout when replacing the packaged receipts.

~~~sh
study=reproduction/main/project-20/test-reserve
work=.local/datasets/mutation-selection/matched-controls-20
python "$study/matched_controls.py" prepare
python src/ours/qwen_sweep/history_prompt_sol.py --input "$work/jobs.jsonl" --output "$work/sol.jsonl" --workers 4
for arm in retrieval individual_overlap; do
    python "$study/matched_controls.py" freeze-text --arm "$arm"
    python "$study/matched_controls.py" native --arm "$arm"
done
python "$study/matched_controls.py" freeze
python "$study/matched_controls.py" native --arm sol_groups
python "$study/matched_controls.py" report
python "$study/matched_controls.py" verify
~~~
