# How much execution history does the Feedback Agent need?

This study varies the first-round results sent to the Feedback Agent in
[Compact](../compact.py). The scheduler still sees all first-round observations.
All six conditions use the same patch, ranking prompts, parent features, execution
budget and numerical scoring rule. Only the review payload changes.

## Protocol

The study uses 20 commits with 1,488 mutant candidates. The same 20 commits, selected after exploratory comparisons, were used for policy development and evaluation. Each policy spends
14,038 distinct mutant–test slots, including the same 2,578 first-round probes.
The scores count confirmed witnesses against the stable two-run reference.
Missing results consume slots and earn no credit. Mean recall gives each
of the 13 commits with witnesses equal weight. The denominators are 59 relevant
mutants and 1,153 witnesses.

The 40 initial ranking responses come from the archived Compact run. For each
condition we called GPT-6.2 Sol (low reasoning, Fast service) anew for 20 reviews,
20 mutant rankings and 20 test rankings. Every condition uses the same instruction
to handle missing data. We reran both native stages for each condition and checked
the probe outcomes against the frozen inputs before executing the second round.
Reference labels are read only by the scorer.

- **None** gives the reviewer the patch without probe records. Parent features and the scheduler's empirical update remain active.
- **Full** shows all probe records, including missing observations.
- **Random 25% and 10%** select nested subsets independently within each commit using one fixed seed, rounded to the nearest pair with at least one row.
- **Relevant only** sends the probes on which the current mutant differs from both the current original and its parent mutant. Selection uses only outcomes already observed in round one.
- **Relevant + summary** also supplies a histogram of output equality codes for the omitted probes.

The time attributed to each policy adds the shared initial ranking measurement
to three fresh phase spans (first native run, second inference, second native run).
Each phase uses up to eight workers. These are sums of measured spans, not a
single uninterrupted end-to-end stopwatch. The inference and native queues can
work on different conditions simultaneously. Raw timings include slow requests.

## Measurements

| Reviewer input | Raw pairs | Mutants / 59 | Witnesses / 1,153 | Mean recall | Comparable runs | Disagreements |
|---|---:|---:|---:|---:|---:|---:|
| Full | 2,578 | 36 | 595 | 70.01% | 14,008 | 0 |
| None | 0 | 35 | 605 | 67.54% | 14,025 | 0 |
| Random 25% | 646 | 36 | 583 | 69.90% | 14,005 | 0 |
| Random 10% | 255 | 36 | 557 | 69.45% | 14,021 | 0 |
| Relevant only | 90 | 36 | 603 | 70.08% | 14,019 | 0 |
| Relevant + summary | 90 | 35 | 595 | 67.45% | 14,025 | 0 |

The history column subtracts the identical patch and instruction cost in None from the review input. It includes the descriptions needed to interpret the supplied observations. The pipeline column includes both rounds and all agents.

| Reviewer input | History tokens | Review input | Pipeline input | Fresh output tokens | Cached input in round 2 |
|---|---:|---:|---:|---:|---:|
| Full | 35,871 | 56,880 | 681,547 | 7,389 | 0 |
| None | 0 | 21,009 | 644,715 | 6,914 | 0 |
| Random 25% | 18,335 | 39,344 | 663,980 | 7,662 | 0 |
| Random 10% | 10,617 | 31,626 | 656,170 | 7,250 | 0 |
| Relevant only | 2,974 | 23,983 | 647,711 | 7,162 | 2,123 |
| Relevant + summary | 3,405 | 24,414 | 648,474 | 7,278 | 0 |

Times in seconds. Review is the median of 20 single requests. The longest request is taken across all 60 fresh calls. Round 2 includes the review and both rerankings. The initial inference span was 48.07 s.

| Reviewer input | Median review | Longest request | Round 2 LLM | Both LLM rounds | Build and test spans | Total |
|---|---:|---:|---:|---:|---:|---:|
| Full | 2.93 | 8.79 | 19.9 | 68.0 | 76.8 | 144.8 |
| None | 2.14 | 6.61 | 17.4 | 65.5 | 75.8 | 141.3 |
| Random 25% | 3.20 | 36.51 | 48.6 | 96.7 | 76.3 | 172.9 |
| Random 10% | 3.50 | 62.46 | 75.7 | 123.8 | 76.2 | 200.0 |
| Relevant only | 2.11 | 37.57 | 50.6 | 98.7 | 74.4 | 173.1 |
| Relevant + summary | 2.22 | 36.21 | 46.9 | 94.9 | 74.8 | 169.7 |

Relevant only retained 90 of 2,578 probes. Against Full it reduced history tokens by 91.7%, review input by 57.8% and total input by 5.0%. The two policies found the same 36 mutants. The net gain of eight witnesses came from Coreutils 12. Recall tied on the other 12 commits with known witnesses. The gap over None in mean recall mostly comes from finding a third witness on Coreutils 3. None found two more witnesses in aggregate than Relevant only.

The Relevant only run had two reranking requests lasting over 37 seconds. Its median review took less time than Full, but the batch took longer. All 360 new responses confirmed the requested model, effort and tier. No retries were needed. This is one run per condition. On the ten commits without an observed first-round witness, None and Relevant only sent identical review prompts. Their selected schedules still differed by 1,906 pair substitutions, without changing the witness counts.

### Scheduler sensitivity (offline replay)

These diagnostics reuse the recorded rankings and stable reference. They do not contribute times or native measurements. The first replay disables direct scoring of observed outcomes. The second gives the scheduler only the individual pairs shown to the reviewer. The optional histogram still affects the reviewer in the summary condition.

| Reviewer input | No direct evidence, mutants | Mean recall | Shown pairs only, mutants | Mean recall |
|---|---:|---:|---:|---:|
| Full | 43 | 56.01% | 36 | 70.01% |
| None | 43 | 53.79% | 43 | 53.79% |
| Random 25% | 47 | 52.62% | 38 | 67.29% |
| Random 10% | 45 | 54.42% | 43 | 55.90% |
| Relevant only | 43 | 51.15% | 36 | 69.02% |
| Relevant + summary | 43 | 52.49% | 35 | 67.45% |

## Verify without calling the API

With the same prepared inputs as [the two-round study](../ROUND_STUDY.md),
run the following from the repository root. The verifier disables outbound API
calls and compares the reconstructed results to [results.json](results.json).

```sh
bash src2/context-study/verify.sh
```

The stage-one inputs are in [paper-runs.tar.gz](../paper-runs.tar.gz).
[runs.tar.gz](runs.tar.gz) contains the new API receipts, schedules, timing
records and native outcomes. The [runner](../history_context.py) checks the
archived prompt hashes and schedules. The [scorer](../history_score.py)
reconstructs selections before checking each scheduled pair against native results.

## Repeat with new model responses

Requires the native toolchain in [ROUND_STUDY.md](../ROUND_STUDY.md) and a
server-side API key. This makes paid requests. Use fresh directories.

```sh
export DELTA_COMPACT_BASE="$(mktemp -d)"
export DELTA_CONTEXT_DIR="$(mktemp -d)"
tar -xzf src2/paper-runs.tar.gz -C "$DELTA_COMPACT_BASE"
python src2/history_context.py infer
python src2/history_context.py native
python src2/history_score.py
```

The new results are written to `$DELTA_CONTEXT_DIR/results.json`. Model
responses, timings and selected pairs can change between runs.
