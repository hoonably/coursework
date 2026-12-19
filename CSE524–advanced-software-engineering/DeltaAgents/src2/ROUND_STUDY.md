# DeltaAgents · original two-round study

This earlier nine-policy experiment supplies the Sol group-scoring control and initial rankings for the feedback study. See the [final report guide](../reproduction/README.md) for the seven submitted rows.

[Report](../publication/DeltaAgents-Report.pdf) · [Commit-level results](results.json) · [Raw receipts](paper-runs.tar.gz)

All nine policies receive the same 20 commits and 14,038 pair slots. A witness must distinguish a changed mutant from both the unmutated target and the same mutant on the parent. An execution counts only when both target observations agree with the independently collected stable reference. Failures use budget but earn no credit. The original 349-mutant comparison is preserved under `bash reproduction/run.sh fixed` and uses a different denominator.

## Verify offline

In the [project Python environment](../README.md#reproduce-the-published-results), run these commands from the repository root.

```sh
bash reproduction/run.sh main
bash reproduction/run.sh report
```

[tables.py](tables.py) replays this archive and checks the native observations against the saved results. The report command builds the frozen submission separately.

## Eligibility and timing

There are 1,488 candidates across 20 commits. All rows are scored against 59 confirmed relevant mutants with 1,153 witnesses. Recall weights the 13 commits with witnesses equally. Every commit contributes to time and attempted executions. A commit with M mutants and T tests with valid unmutated parent outcomes receives min(20, M) × ceil(T / 4) slots. The fixed schedules use the top 20 mutants by parent kills, or all if fewer. Only 28 confirmed mutants are reachable this way. The adaptive schedules can reassign slots and require a known parent mutant outcome. These two policy families therefore have different constraints.

Batch seconds below add timed phase spans with up to eight workers, including waiting for slow requests and failed executions. They exclude reference collection, input preparation and time between commands. Group and file ranking are single passes. The adaptive retrieval controls can proceed immediately from the probe to the next phase within each commit. Both Sol modes synchronize the batch at each phase. No other native arm ran concurrently. These are single measurements, sensitive to service and host load. The native sum below adds each commit's measured build/test duration even when it overlapped with others. The aggregate adds that sum to the inference span for compatibility with the earlier cost accounting. It is not elapsed time.

| Method | Comparable pairs | LLM (s) | Native sum (s) | Aggregate (s) | Batch (s) |
|---|---:|---:|---:|---:|---:|
| ReMT ordering | 13,893 | — | 452.3 | 452.3 | 65.7 |
| Patch word overlap | 13,791 | — | 462.1 | 462.1 | 69.2 |
| REPiR | 13,810 | — | 448.1 | 448.1 | 66.7 |
| Group scoring | 13,780 | 82.3 | 471.5 | 553.8 | 155.3 |
| File ranking | 13,791 | 59.9 | 494.1 | 554.0 | 137.0 |
| Retrieval (Compact) | 14,018 | — | 483.1 | 483.1 | 69.3 |
| Retrieval (Broad) | 14,020 | — | 873.7 | 873.7 | 159.8 |
| DeltaAgents–Compact | 14,003 | 88.8 | 494.6 | 583.4 | 163.4 |
| DeltaAgents–Broad | 14,007 | 220.3 | 806.9 | 1027.2 | 388.2 |

All comparable reruns agreed with the stable reference. Only accepted model responses contribute token counts. The compact timing includes a separate, unscored diagnostic request during its first inference window. It is excluded from the 100 scheduled requests and did not affect the schedules.

## Reading the difference

Both modes found 36 mutants. Their intersection contains 28, leaving eight unique to each. On Coreutils 12 the intersection contains 156 witnesses. Compact alone found 119, and Broad alone found 171. On CLI-37, Broad alone found two more. The other commits had identical witness sets. The net difference is 54. These comparisons describe one run of each mode.

## Controls and ablation

- [Fixed controls](baselines.py) reproduce the parent kill/reach ordering, patch-word group overlap, and REPiR retrieval rules. Group scoring uses 153 blinded Sol requests. [File ranking](file_control.py) uses 171 requests. Neither is allowed to change mutants.
- Both retrieval controls preserve their matching scheduler's caps, budget split and empirical update. They replace model mutant scores with a constant, leaving parent kills to guide probing. Test scores use the best rank within the retrieved top quarter across changed files, scaled from 9 toward 4, with a default of 1.
- [Compact](compact.py) uses 100 requests. [Broad](broad.py) uses 269. Both run a single shared native project setup per commit. The estimated timing from the earlier pipelined Broad run does not enter this comparison.
- [Compact scheduling](capped.py) and [Broad scheduling](rounds.py) mix the original and revised scores with weights of 0.55 and 0.50 on the revision respectively. Without reranking, the revision is replaced by the original. Without direct evidence, the observation map supplied to the scheduler is empty. The reranked model can still have seen the feedback. The ablation measures the incremental value of each input to scheduling, not the causal effect of a particular sentence.
- These policies were developed on the same commits. In particular, the probe and cap study explored 60 allocations. The [earlier pilot](PILOT.md) preserves separate runs and timing conventions. Its scores are excluded from the paper.

## Fresh runs

These commands require the original [native test dependencies](../reproduction/main/project-20/test-reserve/README.md), Git sources, a JDK and a private server-side key at `~/.config/openai/api-key`. They make paid calls to GPT-6.2 Sol with Fast service and low reasoning effort. Use an empty output directory. The model can return different rankings.

```sh
export DELTA_RUN_DIR="$(mktemp -d)"
python datasets/setup_50.py --cohort 20
python reproduction/main/project-20/test-reserve/study.py prepare
python src2/file_control.py
python src2/baselines.py
python src2/compact.py
python src2/broad.py
python src2/tables.py --live --partial
```

Read `$DELTA_RUN_DIR/preview.json` to inspect the nine policies. Keep new runs separate from the archived results.
