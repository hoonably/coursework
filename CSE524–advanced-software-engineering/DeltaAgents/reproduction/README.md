# Reproduce the main results table

From the DeltaAgents project directory on Linux with Git and Python 3.12 or newer:

```sh
bash reproduction/run.sh main
```

This reconstructs the schedules for the **seven methods in Table 2** and scores their recorded native observations on the same 20 commits. It verifies the archived timing values and checks every displayed count, percentage and time against [the submitted table](main_table.tex). It runs on CPU and uses the Python standard library. Model responses and test observations come from the bundled archives.

| Table 2 row | Implementation and evidence |
| --- | --- |
| ReMT, patch word overlap, REPiR, Qwen group scoring | [Ordering](../src2/baselines.py), [verification](../src2/qwen_verify.py), [recorded scores](../src2/qwen-study/scores.json) |
| Sol group scoring | [Scoring](../src2/tables.py), [recorded results](../src2/results.json) |
| DeltaAgents with Qwen and Sol | [Conditional ranking and allocation](../src2/qwen_conditional.py), [Qwen results](../src2/qwen-conditional/results.json), [Sol results](../src2/sol-conditional/results.json) |

The [commit manifest](main/manifest.json) pins the 20 source snapshots and their reference observations. The benchmark uses stored paired source-level mutants. Skipped predictions do not contribute to the table. Recall divides detected relevant mutants by 59. Pair detection rate averages the 13 commits with known relevant pairs. Each row has a budget of 14,038 execution slots.

For a quick comparison using the stored per-commit score summaries, run `python3 reproduction/verify_report.py`. The full replay reconstructs decisions and rescores outcomes. The timing column uses the original measurements.
