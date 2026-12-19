# Compiler paths in training-free mutant ranking

Both models ranked the same 4,007 mutants on 50 commits. The 76 confirmed relevant mutants occur in 18 commits. Each model received 358 blinded packets per condition.

## Ranking at a fixed review budget

| Method | Mean Recall@1–20 | Recall@5 | Recall@10 | Recall@20 | Recall@50 |
| --- | --- | --- | --- | --- | --- |
| Changed-line distance | 32.8% | 10/76 (13.2%) | 16/76 (21.1%) | 20/76 (26.3%) | 45/76 (59.2%) |
| Parent kill count | 19.9% | 8/76 (10.5%) | 13/76 (17.1%) | 31/76 (40.8%) | 67/76 (88.2%) |
| Static ensemble | 42.3% | 12/76 (15.8%) | 20/76 (26.3%) | 29/76 (38.2%) | 56/76 (73.7%) |
| Qwen3-8B · RIP + parent | 29.4% | 10/76 (13.2%) | 16/76 (21.1%) | 19/76 (25.0%) | 46/76 (60.5%) |
| Qwen3-8B · RIP + parent + graph | 33.1% | 10/76 (13.2%) | 15/76 (19.7%) | 23/76 (30.3%) | 48/76 (63.2%) |
| GPT-6.2 Sol (Low) · RIP + parent | 42.1% | 12/76 (15.8%) | 22/76 (28.9%) | 31/76 (40.8%) | 50/76 (65.8%) |
| GPT-6.2 Sol (Low) · RIP + parent + graph | 38.2% | 12/76 (15.8%) | 17/76 (22.4%) | 27/76 (35.5%) | 51/76 (67.1%) |

The mean gives equal weight to each positive-bearing commit. The four budget columns pool individual relevant mutants. The archive retains all 50 commits. The statistical unit of the model comparison is a commit.

## Where the graph changed early recall

| Scope | Commits | Confirmed | Qwen3-8B Δ | Win/tie/loss | GPT-6.2 Sol (Low) Δ | Win/tie/loss |
| --- | --- | --- | --- | --- | --- | --- |
| all | 50 | 76 | +3.8 pp | 4/11/3 | -3.9 pp | 2/9/7 |
| outside_original_24 | 26 | 51 | -1.1 pp | 2/5/1 | -1.0 pp | 1/5/2 |
| without_coreutils_12 | 49 | 37 | +3.8 pp | 3/11/3 | -3.7 pp | 2/9/6 |
| commons-cli-expansion | 16 | 8 | +21.3 pp | 1/1/1 | -13.3 pp | 0/1/2 |
| commons-csv-16 | 16 | 2 | +7.5 pp | 1/1/0 | +7.5 pp | 1/1/0 |
| coreutils-18 | 18 | 66 | -0.9 pp | 2/9/2 | -3.4 pp | 1/7/5 |

The 26-commit subset excludes both the original 12-commit prompt development set and its 12-commit final set. All 50 commits have appeared in earlier project evaluations. The Coreutils case 12 exclusion tests concentration.

In a post hoc check we examined the previously discussed Cli-38 case. Qwen3-8B moved its one confirmed mutant from rank 51 to 7. Excluding Cli-38 changes the graph-minus-control difference to -0.14 points. GPT-6.2 Sol (Low) moved its one confirmed mutant from rank 11 to 18. Excluding Cli-38 changes the graph-minus-control difference to -2.03 points.

## Inference cost

| Method | Retained | Input | Cached input | Output | Allocated seconds | Failed attempts | Extra input | Extra output | Unknown usage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPT-6.2 Sol (Low) · RIP + parent | 358 | 6,745,548 | 3,006,080 | 135,223 | 6,321.0 | 4 | 75,401 | 888 | 0 |
| Qwen3-8B · RIP + parent | 358 | 2,511,743 | 0 | 6,155 | 114.5 | 0 | 0 | 0 | 0 |
| GPT-6.2 Sol (Low) · RIP + parent + graph | 358 | 7,212,336 | 3,134,208 | 124,701 | 6,628.2 | 0 | 0 | 0 | 0 |
| Qwen3-8B · RIP + parent + graph | 358 | 2,992,049 | 0 | 6,155 | 127.2 | 0 | 0 | 0 | 0 |

Retained token counts come from each model's runtime. Cached input is a subset of input. Qwen time allocates batch seconds equally across its prompts. Sol time sums sessions and any in-session retries. Extra token counts cover reported usage for failed attempts. The released data distinguish retries from discarded sessions.

| New queue | Packets | Request span (s) | Cold-inclusive span (s) |
| --- | --- | --- | --- |
| qwen-control | 160 | 24.4 | 49.9 |
| qwen-graph | 358 | 64.1 | 89.6 |
| sol-graph | 358 | 486.9 | 486.9 |

Qwen cold-inclusive time starts before loading the engine. Sol timing starts at the first session attempt. Both spans end at the last usable response and exclude teardown and scoring. The fresh Qwen control queue includes 152 previously unmeasured judgments and eight repeatability checks. All eight control repeats reproduced the archived grades and input token counts. The table of model costs uses the original responses for those eight packets. Earlier shared runs contributed 206 Qwen controls and all 358 Sol controls.

## Observed fault revelation at budget 100

| Method | Reproduced commits | Median APFD on reproduced commits | Fault detection at 100 | Median APFD bounds on all 50 |
| --- | --- | --- | --- | --- |
| GPT-6.2 Sol (Low) · RIP + parent | 46/50 | 0.0% | 32.8%–42.8% | 0.0% |
| Qwen3-8B · RIP + parent | 46/50 | 0.0% | 30.3%–40.7% | 0.0% |
| GPT-6.2 Sol (Low) · RIP + parent + graph | 46/50 | 0.0% | 32.1%–42.6% | 0.0% |
| Qwen3-8B · RIP + parent + graph | 46/50 | 0.0% | 30.6%–40.8% | 0.0% |

This secondary endpoint replays the frozen fault-trigger evidence with the same 100 random seeds and test-selection rule as the original evaluation. Bounds include unresolved trigger outcomes. The all-50 interval also allows either first-step detection or no detection in commits whose original fault trigger could not be qualified.

## Reproduction

The archived replay checks prompt and runtime signatures, candidate membership, complete receipt coverage, Qwen token counts and the original Sol positive ranks. From the repository root run

```bash
python3 -B src/ours/graph_context/model_results.py --verify
```

To repeat inference in a fresh checkout, prepare the baseline and graph queues, run the model workers, then score their receipts. The graph preparation uses the model environment to verify the templated token counts. GPU indices 0 and 1 are used for Qwen. The Sol worker needs an authenticated Codex CLI session.

```bash
python3 -B src/ours/graph_context/model_jobs.py control
.local/datasets/mutation-selection/model-env/bin/python -B src/ours/graph_context/model_jobs.py graph
python3 -B src/ours/graph_context/model_run.py qwen-control
python3 -B src/ours/graph_context/model_run.py qwen-graph
python3 -B src/ours/graph_context/model_run.py sol-graph --workers 14
python3 -B src/ours/graph_context/model_results.py --score-local
```

A new run writes its independent results under the local graph-50 work directory. The versioned registration and published receipts remain the reference for replay.
