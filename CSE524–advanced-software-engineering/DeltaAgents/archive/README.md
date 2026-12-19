# Exploratory studies

These are earlier experiments with distinct cohorts or questions. The [report reproduction guide](../reproduction/README.md) covers the final results and supplementary analyses.

| Question | Retained material |
| --- | --- |
| How did test filtering perform on the broader cohort? | [50-commit fixed filtering and original baseline receipts](studies/docs/final-evaluation/fixed-filter-50/README.md) · [File ranking extension](studies/docs/final-evaluation/file-ranking-50/README.md) |
| Do learned mutant rankings or selective model verification improve recall? | [Qwen + XGBoost](studies/docs/final-evaluation/qwen-xgboost.md) · [Feature ablations](studies/docs/final-evaluation/sol-low-ablation/README.md) · [Ensemble verification](studies/docs/final-evaluation/ensemble-verification/README.md) |
| Does history or a different way of combining decisions help? | [Proposal experiments](studies/docs/final-evaluation/proposal-50/README.md) · [History prompts](studies/docs/final-evaluation/history-prompts/README.md) · [Combined test rankings](studies/src/experiments/parent-evidence/README.md) |
| How were the alternative datasets and baselines built? | [MART data construction](studies/src/ours/dataset_construction/README.md) · [ReMT baseline](studies/src/gyu/baseline_ReMT/README.md) |

Paths inside historical guides refer to the repository layout at the time of the experiment. To run an archived study, create a separate checkout layout with `python3 archive/materialize.py /tmp/deltaagents-history`, change into it, then follow the corresponding guide. Fresh model and native runs require their original external toolchains.
