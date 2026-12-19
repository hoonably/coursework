# Reference observations and earlier fixed-pool study

For the current paper see the [feedback study](../../src2/context-study/README.md) and [baseline protocols](../../src2/ROUND_STUDY.md). Run `bash reproduction/run.sh fixed` to reproduce the earlier fixed-pool study. This directory contains the report cohort, reference observations, baseline receipts, schedules, scoring code and both ablations.

1. [manifest.json](manifest.json) fixes the commit IDs and checksum of the 20-commit observation bundle. [baseline_policy.py](baseline_policy.py) implements the patch-word overlap rule for groups of tests.
2. [project-20/test-reserve](project-20/test-reserve/README.md) contains the shared-file prompts and controls. [parent-evidence](parent-evidence/full_native.py) implements a list per mutant and its masked-parent-status ablation. [file-diff-ablation](file-diff-ablation/run.py) removes the diff from the shared-file prompt.
3. [check_tables.py](check_tables.py) aggregates the stored native outcomes by commit and checks the archived fixed-pool tables. The [report map](../README.md) identifies the exact source for every figure and table.

Four baseline arms reuse the 20 corresponding per-commit receipts from an earlier 50-commit run. Their raw schedules, observed outcomes and elapsed times are preserved in `filter-receipts.json.gz`. The cohort was chosen after exploratory comparisons.
