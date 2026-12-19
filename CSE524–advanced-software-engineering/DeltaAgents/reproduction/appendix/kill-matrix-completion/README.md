# Predicting the skipped kill-matrix cells

This side experiment replays both published one-list-per-file schedules on the main 20 commits. For a given mutant, a cell is killed when the mutant output differs from the unmutated program on the same revision. Both policies have the same 14,038 scheduled and 41,777 skipped cells.

For each skipped test, identify other tests in its Java class or Coreutils command with the **same vector of parent kill statuses across the selected mutants**, including unknowns. On the same mutant, look up the native outcomes of just the scheduled tests in this group. When at least two have known outcomes and all agree, use their kill status. Otherwise reuse the parent status. The prediction function receives only parent evidence, the schedule and its native observations. The scorer compares predictions with stable repeated target outcomes, using the paper's paired denominator (both parent and target known).

| File-list scheduler | Scored skipped cells | Parent reuse errors | Completion errors | Corrected / introduced | Improved / tied / worse commits |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPT-6.2 Sol (Low) | 41,224 | 343 | 185 | 158 / 0 | 2 / 18 / 0 |
| Qwen3-8B | 41,184 | 684 | 384 | 301 / 1 | 4 / 16 / 0 |

Coreutils-12 accounts for 154 of 158 Sol corrections and 266 of 301 Qwen corrections. Outside that commit, net improvements are 4 and 34 cells respectively. The result describes matrix reconstruction on this exploratory cohort. Witness recovery uses only executed tests and stays fixed. This replay adds no LLM requests or native executions and does not measure a wall-time speedup.

[Seshat](https://doi.org/10.1145/3510417) studies learned prediction at mutant–test granularity. Here we compare parent reuse with a deterministic predictor that also sees the budgeted executions on the target revision.

## Reproduce

From the repository root with the report dependencies installed:

```sh
python datasets/setup_50.py --cohort 20
python reproduction/main/project-20/test-reserve/study.py prepare
python reproduction/main/project-20/test-reserve/study.py restore
python reproduction/appendix/kill-matrix-completion/run.py
```

The script checks schedule hashes and reproduces each commit's published reuse errors before writing [the per-commit results](results.json).

## Direct kill predictions

Each model predicts the omitted cells of its own frozen file-list schedule. Every packet refers to one mutant and carries the patch excerpt, mutation and local context, test descriptions and parent statuses. It includes the available kill statuses from that mutant's scheduled executions. An anonymous group ID supplies the same parent-profile equivalence relation as the deterministic predictor. Neither the rule's proposed answers nor the skipped target outcomes appear in the input. Each answer contains explicit kill/survive bits for up to 96 tests, grouped by eight. The scoring code first verifies complete coverage, prompt signatures and signed answer shapes, then reads the stable target observations. Unknown references are excluded identically for all three methods.

| Scheduler and predictor | Scored | Reuse errors | Rule errors | Direct errors | Corrected / introduced vs reuse | Additional input / output tokens | Inference span |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT-6.2 Sol (Low) | 41,224 | 343 | 185 | 11 (0.027%) | 333 / 1 | 10,857,016 / 61,147 | 440.0 s |
| Qwen3-8B | 41,184 | 684 | 384 | 7,326 (17.788%) | 426 / 7,068 | 3,385,364 / 79,977 | 198.5 s |

Direct Sol improved on the rule on 3 commits and tied on 17. Qwen had more errors than the rule on all 20. The timings are additional first-to-last parallel inference spans on different backends. Each three-way comparison uses identical cells within its scheduler. The two schedules leave different cells unexecuted.

After the setup commands above:

```sh
study=reproduction/appendix/kill-matrix-completion/direct.py
python "$study" prepare
python "$study" verify
```

For new inference, use the repository's pinned Qwen vLLM environment and the authenticated, tool-isolated Sol CLI worker. Run each command from the repository root with the appropriate environment active. Separate Qwen workers can share the input and output using one device per process. Export only after all 610 responses for that model are complete. Export replaces the bundled predictions, so use a separate checkout for a fresh measurement.

```sh
work=.local/datasets/mutation-selection/direct-kill-matrix-20
workers=src/ours/qwen_sweep
CUDA_VISIBLE_DEVICES=0 VLLM_BATCH_INVARIANT=1 python "$workers/history_prompt_worker.py" --input "$work/qwen8-jobs.jsonl" --output "$work/qwen8.jsonl" --batch-size 8
python "$workers/history_prompt_sol.py" --input "$work/sol-jobs.jsonl" --output "$work/sol.jsonl" --workers 12
python reproduction/appendix/kill-matrix-completion/direct.py export
```
