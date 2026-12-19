# Qwen3-8B semantic feature sweep

This experiment applies the commit-intent and mutant-semantics feature schemas in `ours/llm_augmentation` to the original 18 Coreutils and 16 Commons CSV changes. It uses the source-level paired mutants and repeated test outcomes in `src/history_selection/results/full-cohort`. These data and static features differ from the four-commit MART pilot. No test outcome, kill count or training label is included in a Qwen input.

## Result

On the nine development commits the best three configurations each found 2 confirmed relevant mutants in 90 selections. They all used the initial ±6 lines, no follow-up and full semantic features, with XGBoost depth 6 and patience 50. The tree caps (100, 500, 3000) tied, so the declared rule selected 100.

| Method | Development hits / 90 | Final Coreutils hits / 40 | Final Commons CSV hits / 40 |
| --- | ---: | ---: | ---: |
| Distance to changed lines | 2 | 0 | 1 |
| Parent kill count | 0 | 1 | 0 |
| Static XGBoost | 0 | 0 | 1 |
| Static plus commit features | 0 | 0 | 1 |
| Static plus commit and mutant features, tuned | 2 | 2 | 1 |
| Qwen with the four-commit pilot preset | 0 | 0 | 1 |

The eight final commits contained 14 confirmed positives. The winning configuration selected 3, with another 18 selected mutants unresolved. Both extra confirmed hits over static XGBoost were adjacent operators at lines 1675 and 1676 of the same condition inside `tail_lines` in Coreutils commit `d461bfd274`. The other three final Coreutils commits contributed zero hits for this configuration. The initial ±12/adaptive ±55 policy actually retrieved extra source for 5 of 3464 mutants.

The first run completed in 6 min 33 s with four NVIDIA H200s, including model loading and offline analysis. Actual shared work across the grid used 20,842 model requests, 22,902,502 input tokens and 4,009,369 generated tokens. These batched request totals count identical first passes only once. Per-policy costs in [costs.csv](results/costs.csv) describe each complete run in isolation. [All development configurations](results/development.csv) · [Per-case final and development selections](results/cases.csv) · [Machine-readable report](results/summary.json)

## Protocol

- Each project contributes its oldest half for initial history, the middle commits for parameter selection, and the latest four as a final holdout. Development consists of five rolling Coreutils predictions and four rolling Commons CSV predictions. Each development prediction trains from strictly earlier project commits. Final models use only pre-holdout commits from their project. The final four in each project share one fixed historical training set.
- All candidates, including unknowns, can be ranked. Unknown labels are excluded from fitting. Confirmed hits among the first ten candidates per commit are the primary metric. If fewer than ten exist, every candidate is selected. Equal model scores are resolved by distance to changed lines and then mutant ID. Random expectation uses the same per-commit budget.
- Frozen Qwen3-8B in BF16 uses greedy structured decoding with thinking disabled. Source is read from the supplied pre/post pair and the matching post-commit Git blob. The initial window is ±6, ±12 or ±24 lines. The second window is disabled, ±24 or ±55 lines. A second pass requires an eligible model request for a different window. With extra lookup disabled the prompt explicitly marks the first pass as final. A change between the two policies can come from that instruction as well as the extra evidence. The two extra widths reuse identical first-pass answers for each initial radius.
- The ranker receives static features alone, static plus two commit fields, or both plus five mutant fields. It uses XGBoost depths 2, 4, 6, 10, tree limits 100, 500, 3000 and patience 10, 25, 50. The parameter grid has 396 distinct configurations. Each depth shares identical boosting prefixes across tree limits and patience choices. The latest historical suffix with both labels in both partitions controls early stopping. If a historical split cannot support early stopping, all known historical labels train the fixed tree count. With one historical class or less the ranker uses distance to the change.
- The winner maximizes confirmed development hits. Ties prefer fewer development Qwen calls, the simpler source policy, and then smaller depth, tree limit and patience. Comparisons on the final commits include each feature family's locked winner, the fixed pilot preset (±12/±55, depth 10, 3000 trees, patience 50), distance and a parent-kill-count ranking. Only the parent-kill baseline reads parent executions for ranking. The holdout is specific to this sweep, and earlier project work already used these public benchmark cases.

## Run

Use Python 3.12, CPU XGBoost and NumPy for the driver, and a CUDA environment with vLLM for extraction. The tested vLLM environment uses the local Hugging Face snapshot of `Qwen/Qwen3-8B` at revision `b968826d9c46dd6066d109eabc6255188de91218`. The model must already be cached. Run from the repository root with both dataset packages and the frozen observation archive available.

```bash
.local/datasets/mutation-selection/model-env/bin/python src/ours/qwen_sweep/run.py \
  --inference-python /home/hoon/.conda/envs/autoresearch-agent/bin/python \
  --gpus 0 1 2 3
```

Change the two Python paths for a different machine. Each worker holds a project GPU lease and claims batches from a shared queue. A rerun reuses completed inference for the same model, source and cohort. Raw structured predictions, token counts, timings and the campaign receipt are under `.local/datasets/mutation-selection/qwen8b-semantic-sweep/`. Reported inference seconds sum measured batch times, so they describe model work on the four concurrent workers. The wall time comes from the campaign receipt.

The `results/` directory contains all development configurations, per-case selections for the locked comparisons, per-condition inference costs, the locked settings, and the numeric feature matrices. Feature matrices are ordered by frozen mutant ID lists and use the declaration order of the upstream feature schema. A stored label of -1 indicates an unresolved observation.
