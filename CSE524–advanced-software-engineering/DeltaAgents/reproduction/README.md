# Reproducing DeltaAgents

From the repository root, run `python3 reproduction/verify_report.py` for a standard-library check of the exported counts, rates and times. To replay the recorded decisions and native test outcomes, install the [CPU dependencies](../README.md#reproduce-the-published-results) and run `bash reproduction/run.sh main`. Use Python without optimization because the replay relies on assertions.

| Final report | Evidence and code |
| --- | --- |
| Table 1 · Subjects | [Commit manifest](main/manifest.json) and [per-commit counts](../src2/qwen-study/scores.json) |
| Table 2 · Model-free controls and Qwen group scoring | [Schedules and native outcomes](../src2/qwen-study/README.md) |
| Table 2 · Sol group scoring | The `group` entry in [Sol runs](../src2/results.json), verified by [tables.py](../src2/tables.py) |
| Table 2 · DeltaAgents | [Qwen](../src2/qwen-conditional/results.json) and [Sol](../src2/sol-conditional/results.json) use the [same decision replay](../src2/qwen_conditional.py) |
| Table 3 · Feedback inputs | [Six conditions](../src2/context-study/README.md) and [verification](../src2/context-study/verify.sh) |
| Figures 1–3 | [Architecture](../report/final/figures/agent-loop.py), [Sol versus ReMT](../report/final/figures/round_results.py) and [shared mutants](../report/final/figures/gen_fig_filtering.py) |

## Reading the records

The portable benchmark contains paired source-level mutations from the project generator. The replay uses those stored candidates and does not run MART. The fixed controls schedule tests on 349 mutants. Both DeltaAgents runs can reallocate slots across the candidate pool. All seven rows use the same 59 known positives and 14,038 execution slots.

The archived field `recall` in the conditional runs is the **pair detection rate** averaged over the 13 positive commits. The report's **Recall** is the number of detected mutants divided by 59. Figure 3 compares detections on the intersection of 48 relevant mutants tested by both models. Table 3 uses a separate set of shared initial runs for all six feedback conditions.

Timings come from the measured batch phases. The offline replay checks stored timings and does not benchmark inference again. Model-free and Qwen controls use `summary.seconds`, Sol group scoring uses `summary.elapsed`, and DeltaAgents uses `clock.batch_s`.

## Build a local copy

Run `bash reproduction/run.sh report` with Tectonic or latexmk and BibTeX. The build uses the checked-in figures and writes `.local/report/final.pdf`. The [submitted PDF](../publication/DeltaAgents-Report.pdf) stays unchanged. For the original layout, set `ACM_TEMPLATE_DIR` to the directory containing `acmart.cls` (v2.19) and `ACM-Reference-Format.bst`.

## Earlier fixed-pool experiment

The presentation and the demo's results view compare test orderings on 349 fixed mutants. These have a different reference population. Run `bash reproduction/run.sh fixed` for the original checks.

## Supplementary analyses

| Analysis | Population and evidence | Implementation |
| --- | --- | --- |
| Grade distribution | Scores over 3,852 file–test pairs. | [Presentation plot](appendix/test_grade_distribution.pdf) · [Generator](appendix/test_scheduling.py) |
| Protocol | Study design, scoring and execution details for the 20 commits. | [Protocol source](appendix/experiment_protocol.tex) |
| Graph context | Mutant ranking with and without compiler path context. | [Graph extraction, model inputs, outcomes](appendix/README.md) |
| Skipped outcomes | Prediction of skipped kill-matrix cells after scheduled executions on the 20 commits. | [Parent reuse, rule and direct predictions](appendix/kill-matrix-completion/README.md) |
| Full comparison | Eleven methods at the same execution budget, plus ordinary kill rates for the parent ordering and file-level schedules. | [Full comparison](appendix/all_controls.tex) · [Table verifier](main/check_tables.py) |

Run `bash reproduction/run.sh appendix` for the archived graph and prediction studies. They are separate from the current paper.
