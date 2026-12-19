# Does the existence of a graph path help without an LLM?

This is a retrospective diagnostic proposed after examining the model results. The rule and evaluation below were specified before computing this rule's scores.

For each commit, start with every frozen candidate sorted by increasing distance to an edited line, then by candidate ID. Stably move a candidate to the first group when either original-program revision has a published path. A dependency/call path, a control-flow path and a shared compiled node all qualify. The second group retains every remaining candidate. Within each group preserve the original distance and ID order. The rule receives no labels, model grades, parent test outcomes or test feedback.

Compare this one rule with the same distance ordering on all 50 commits and on the cohorts formed by excluding the known Cli-38 example, Coreutils case 12, and both together. Score mean macro Recall@1–20, pooled Recall@5/10/20/50 and paired positive-commit wins/ties/losses using the ranking study's scorer. Report preprocessing time separately. This protocol specifies no parameter sweep.

## Results

Across the 50 commits the binary rule found one additional confirmed mutant at K=20. That site moved from rank 21 to 20 in Coreutils case 12. The confirmed Cli-38 mutant stayed at rank 12 despite its seven-edge compiler path. Prioritizing the 2,273 sites with a path changed mean macro recall by 0.02 percentage points. Among the 18 positive commits, one improved and 17 tied. This measurement evaluates the availability of a path. The contents of its edges and source statements played no part in the rule.

| Cohort | Ranking | Positive commits | Mean macro R@1–20 | R@5 | R@10 | R@20 | R@50 | W/T/L |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| All 50 | Distance | 18 | 32.78% | 10/76 (13.2%) | 16/76 (21.1%) | 20/76 (26.3%) | 45/76 (59.2%) | — |
| All 50 | Path first | 18 | 32.80% | 10/76 (13.2%) | 16/76 (21.1%) | 21/76 (27.6%) | 45/76 (59.2%) | 1/17/0 |
| Exclude Cli-38 | Distance | 17 | 32.06% | 10/75 (13.3%) | 16/75 (21.3%) | 19/75 (25.3%) | 44/75 (58.7%) | — |
| Exclude Cli-38 | Path first | 17 | 32.08% | 10/75 (13.3%) | 16/75 (21.3%) | 20/75 (26.7%) | 44/75 (58.7%) | 1/16/0 |
| Exclude Coreutils 12 | Distance | 17 | 34.18% | 8/37 (21.6%) | 12/37 (32.4%) | 14/37 (37.8%) | 18/37 (48.6%) | — |
| Exclude Coreutils 12 | Path first | 17 | 34.18% | 8/37 (21.6%) | 12/37 (32.4%) | 14/37 (37.8%) | 18/37 (48.6%) | 0/17/0 |
| Exclude both | Distance | 16 | 33.50% | 8/36 (22.2%) | 12/36 (33.3%) | 13/36 (36.1%) | 17/36 (47.2%) | — |
| Exclude both | Path first | 16 | 33.50% | 8/36 (22.2%) | 12/36 (33.3%) | 13/36 (36.1%) | 17/36 (47.2%) | 0/16/0 |

W/T/L compares each positive commit's mean recall over integer budgets 1 through 20. Each pooled column gives the number of confirmed mutants found at that per-commit budget, divided by the total confirmed mutants in the cohort.

### Observed CPU cost

- Original-program graph rebuild (100 graphs, four workers per stage) took 23.966 s.
- Reading frozen distance plans and decompressing the published path evidence took 0.278 s.
- Constructing both candidate orders across the 50 commits took 0.0055 s.
- No model calls, tokens, or native mutant tests. Ranking time excludes offline scoring.

The times above are single observed CPU wall-clock measurements. The rule consumed the published path evidence. The shared compiler cost is given separately and excludes projecting its graphs onto candidate paths; projection was completed before this replay. The score changes do not establish a general benefit for the path-first rule.

## Reproduce

Run `python3 src/ours/graph_context/path_priority.py` at the repository root. It creates both full rankings before opening the target labels, routes them through the ranking study's scorer, and checks the distance results for every commit against the published baseline.
