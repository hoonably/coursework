# Pilot runs before the final matched comparison

Use the [final report guide](../reproduction/README.md) for the report. Here, “paper” refers to the earlier file-ranking design used in the presentation.

This is an exploratory extension of the interactive demo. The paper's experiment and the earlier two-round schedules remain unchanged. We reused the same 20 commits and the same number of mutant–test slots **per commit**. Selection may change the mutants, so we score every method against the full candidate inventory (1,488 mutants, 59 known positives, 1,153 witnesses). Mean recall averages the 13 commits with evidence. The paper's 84.23% uses only the 8 informative commits in its smaller fixed pool.

## Results on the same 20 commits

| Method | Mutants / 59 | Witnesses / 1,153 | Mean recall | Inference (s) | Build + test (s) | Time taken (s) | Batch elapsed (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| File control | 28 | 477 | 44.34% | 59.9 | 494.1 | 554.0 | 137.0 |
| Broad | 37 | 568 | 78.81% | 208.5 | 1,201.5 | ~1,410.0 | — |
| Compact | 36 | 544 | 69.56% | 88.8 | 494.6 | 583.4 | 163.4 |
| Direct | 47 | 405 | 60.78% | 118.7 | 504.2 | 622.9 | 194.8 |

Compact improved on the fresh file ranking by eight mutants and 67 witnesses at a 5.3% time premium. Direct covered more distinct mutants at the expense of repeated evidence. On Coreutils 12 alone, Direct found 33 mutants with 200 witnesses versus 19 with 363 for the file control. Across the other 19 commits Direct found 205 witnesses versus 114. Among 428 scoreable, unique Direct predictions still unexecuted at the end, 24 were wrong versus 38 errors reusing parent results. Six more lacked a stable reference. Predictions are a selected subset of skipped pairs.

All four arms scheduled 14,038 different pairs apiece. The numbers comparable against stable outcomes were 13,791, 14,008, 14,003 and 14,006 respectively, with no disagreements on comparable pairs. Failures and missing results receive no discovery credit. The existing paper run rescored on this inventory gives 28 mutants, 513 witnesses and 48.87% mean recall. It used a different client and is separate from the fresh file control.

## Protocol

1. Load the patch, local mutation context, test descriptions and parent outcomes. No current mutant outcome or reference label is supplied before the first choice. New policies require a known parent result for eligible pairs. The original file method keeps its original eligibility rules.
2. Spend part of the budget on a first round of actual C or Java executions. Pass only the selected observations to the feedback model. Equality codes compare parent original, parent mutant, changed original and changed mutant. Missing observations cannot establish witnesses.
3. Ask Sol for separate suggestions about mutants and tests. Rerank both, favor mutants with observed witnesses, and forbid a repeated pair from using another slot. Skipped and predicted pairs receive no discovery credit. The scorer separately checks the observations against the stable reference.
4. Report inference elapsed time plus summed per-commit build/test durations. This cost includes retries within each phase. The elapsed time of a concurrent batch is a different measure. Token totals count accepted responses. Model, service and reasoning settings were GPT-6.2 Sol, Fast, Low. API inference used up to eight workers. Timings are single runs, sensitive to API delays, native timeouts and CPU contention.

## Variants

- **File control** reissues the original 171 file/test packets using the Responses API, then reruns the top quarter of each shared list. It uses the 349 original mutants. The paper used Codex, so even with matching prompts the new grades can differ.
- **Broad** uses 32% of the budget to probe up to 40 mutants. It grades candidates in batches, then adapts the remaining allocation across the full pool without a build cap. Its two native phases each prepare the project. The pilot used up to 12 native workers and overlapped stages across commits. Inference spans are reconstructed from response records by phase. Treat this time as approximate.
- **Compact** uses five calls per commit. Sol shortlists mutants and tests, analyzes the first round, then updates each shortlist. The scheduler combines these ranks with parent kills and first-round evidence. It uses an 18% target with a minimum probe for small budgets. The first/second build caps are 50/20 for C and 10/10 for Java. It prepares the original project once per commit. Mutant builds are still charged in both rounds.
- **Direct** keeps the same five roles. Both test prompts also receive mutant context and parent kills. Sol nominates one test to prioritize and one test to predict per shortlisted mutant when possible. A prediction moves that test down the queue. Predicted pairs that later run are excluded from prediction scoring. Other unchosen tests are skipped. Build caps change to 36/18 and 8/9. This scales the small demo to a shared budget, without the demo's fixed two-of-six rule.
- **Ablations** replay alternative second-round schedules against frozen measurements. They hold the first round and budget fixed. Static means no observations or second model pass. Advice uses revised model ranks without the explicit reward for observed witnesses. Evidence updates priorities from outcomes without calling Sol again. Full combines both. The two components can disagree. Revised ranks include another inference pass, so the comparison cannot isolate the wording of feedback alone.

These variants were developed against the same cohort. The pilot also replayed 60 initial allocations across three caps, four budget fractions and five mixtures of semantic and historical scores. This is parameter exploration on known data, not a held-out estimate. Compact and direct change several factors at once.

## What feedback adds

The following comparisons share the first round within each variant. The missing-feedback alternatives use frozen outcomes for scoring. Only the full configurations were executed natively in both rounds. Direct masks use fresh second-round requests with model advice removed. In the evidence condition the scheduler still receives observed outcomes. In the static condition only already-used IDs are retained.

| Variant | Round-two signal | Mutants | Witnesses | Mean recall |
|---|---|---:|---:|---:|
| Broad | Static | 39 | 326 | 53.79% |
| Broad | Evidence | 36 | 542 | 70.71% |
| Broad | Full | 37 | 568 | 78.81% |
| Compact | Static | 41 | 263 | 50.96% |
| Compact | Evidence | 35 | 596 | 66.69% |
| Compact | Full | 36 | 544 | 69.56% |
| Direct | Static | 47 | 266 | 51.70% |
| Direct | Evidence | 47 | 415 | 61.04% |
| Direct | Full | 47 | 405 | 60.78% |

Evidence consistently increased witness recovery over the static policy. Generated advice did not consistently improve on using observed outcomes alone. The comparison mixes rank updates and stochastic inference. The models did not learn persistent parameters across commits.

## Recheck

Follow the main reproduction setup and restore the reference, file packets and schedules. In the project Python environment, from the repository root, the following command rechecks the saved native outcomes without network access.

```sh
export DELTA_RUN_DIR="$(mktemp -d)"
tar -xzf src2/rounds-replay.tar.gz -C "$DELTA_RUN_DIR"
python src2/measure.py
```

For a fresh paid run use a new output directory, the server-side key file and the original native dependencies. Start the control and each two-round method separately. Each command below finishes before the next starts.

```sh
export DELTA_RUN_DIR="$(mktemp -d)"
python src2/file_control.py
python src2/rounds.py rank
python src2/rounds.py first
python src2/rounds.py review
python src2/rounds.py second
python src2/capped.py sweep
python src2/compact.py
python src2/direct.py
python src2/mask_feedback.py
python src2/measure.py
```

The default run directory is `.local/rounds`. The four broad stages can also be pipelined on the same host. Use a fresh directory to avoid mixing cached responses with new measurements.
