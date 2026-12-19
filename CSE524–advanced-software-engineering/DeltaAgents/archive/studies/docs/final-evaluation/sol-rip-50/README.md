# GPT-6.2 Sol (Low) and RIP-guided mutant ranking on 50 commits

RIP with parent observations located 31/76 confirmed relevant mutants by rank 20, compared with 27/76 using the same code alone. On the additional 38 commits the mean recall over ranks 1–20 went from 46.2% with code alone to 42.3% with RIP and parent observations. The early-recall gain that motivated the expansion did not repeat on those commits.

50 commits, 4,007 candidates, 76 confirmed relevant mutants, 18 positive-bearing commits. All three prompt conditions grade every candidate with anonymized code and no tools. The 12 commits that motivated this expansion contribute 372 reused packet responses. We ran 702 new authenticated sessions on the other 38. The latest 12 were selected chronologically within each project. Earlier project analyses had already used the underlying benchmark throughout.

| Method | Mean Recall@1–20 | Hits @5 | Hits @10 | Hits @20 | Input tokens | Output tokens |
|---|---:|---:|---:|---:|---:|---:|
| Changed-line distance | 32.8% | 10/76 | 16/76 | 20/76 | 0 | 0 |
| Parent kill count | 19.9% | 8/76 | 13/76 | 31/76 | 0 | 0 |
| MuDelta-inspired static ensemble | 42.3% | 12/76 | 20/76 | 29/76 | 0 | 0 |
| Code only | 41.0% | 13/76 | 18/76 | 27/76 | 6,443,707 | 132,031 |
| Code + RIP | 42.6% | 13/76 | 17/76 | 30/76 | 6,462,989 | 139,997 |
| Code + RIP + parent observations | 42.1% | 12/76 | 22/76 | 31/76 | 6,745,548 | 135,223 |

Mean Recall@1–20 gives each commit with at least one confirmed positive the same weight and averages every integer prefix. The pooled hit counts can be divided by 76 for pooled recall. Baselines share the same candidate universe; the static ensemble was trained on prior labeled commits and the parent rule needs archived executions.

## Where did the effect appear?

| Scope | Positives | Code | RIP | RIP + parent | RIP + parent vs code (win/tie/loss) |
|---|---:|---:|---:|---:|---:|
| all | 76 | 41.0% | 42.6% | 42.1% | 8/8/2 |
| additional 38 | 56 | 46.2% | 43.2% | 42.3% | 4/7/1 |
| original 12 | 20 | 30.7% | 41.4% | 41.6% | 4/1/1 |
| without coreutils 12 | 37 | 42.7% | 44.2% | 43.5% | 7/8/2 |
| coreutils-18 | 66 | 35.6% | 43.1% | 42.0% | 6/7/0 |
| commons-csv-16 | 2 | 97.5% | 42.5% | 42.5% | 0/0/2 |
| commons-cli-expansion | 8 | 27.0% | 40.7% | 42.3% | 2/1/0 |

The three largest absolute per-commit changes in the primary contrast are shown below. Each positive-bearing commit contributes equally to the primary mean.

| Project and case | Confirmed | Code only | RIP + parent | Difference | Change in hits @20 |
|---|---:|---:|---:|---:|---:|
| commons-csv-16 Csv-10 | 1 | 100.0% | 0.0% | -100.0 pp | -1 |
| commons-cli-expansion Cli-38 | 1 | 5.0% | 50.0% | +45.0 pp | +0 |
| coreutils-18 15 | 2 | 7.5% | 40.0% | +32.5 pp | +1 |

## Cost of the additional 38 commits

The new calls spanned 934.5 seconds from the first scored request's start to the last scored response. The initial run used 20 workers and resumed with 14 after the Codex CLI retried its WebSocket connection over HTTPS. The successful retry kept all prompt and model settings. The table below sums individual session times, including overlapping requests. Input tokens include cached input.

| Condition | Requests | Input | Cached input | Output | Summed session seconds |
|---|---:|---:|---:|---:|---:|
| Code only | 234 | 4,187,393 | 1,949,312 | 82,652 | 4015.7 |
| Code + RIP | 234 | 4,200,029 | 1,969,024 | 87,023 | 4096.2 |
| Code + RIP + parent observations | 234 | 4,376,500 | 2,000,768 | 84,671 | 4036.4 |

New failed attempts: 13 (additional reported 240,984 input and 3,100 output tokens; 0 attempts with no reported usage).

[Protocol](protocol.md) · [Per-commit metrics, all scopes, and costs](results.json) · [Registration](registration.json)

[Frozen candidate inputs](inputs.json.gz) · [New scored responses](fresh-receipts.json.gz) · [Original twelve-commit comparison and reused responses](../history-prompts/README.md)

From the repository root, recompute the metrics and compare the twelve reused commits' per-commit rankings with the original publication. No model or GPU is required.

```sh
python3 -B src/ours/qwen_sweep/sol_rip_50.py verify
```

To run the 702 fresh requests using the frozen input snapshot, run the following commands from the repository root in the project’s model environment with an authenticated ChatGPT Codex CLI. Existing matching receipts are verified and skipped. A new service run can return different grades.

```sh
python3 -B src/ours/qwen_sweep/sol_rip_50.py prepare
stage=.local/datasets/mutation-selection/sol-rip-50-v1
python3 -B src/ours/qwen_sweep/history_prompt_sol.py --input "$stage/fresh-jobs.jsonl" \
    --output "$stage/fresh-receipts.jsonl" --workers 14 --floor 0
```
