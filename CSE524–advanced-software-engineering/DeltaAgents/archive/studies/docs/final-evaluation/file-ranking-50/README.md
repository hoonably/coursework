# Shared file-level test ranking across 50 commits

Every scheduling policy uses the same parent-kill selection and reruns the first quarter of the eligible tests per mutant, rounded up. The original 20 cases supply the published inputs, decisions and native outcomes. The other 30 use the frozen method and new Qwen3-8B and GPT-6.2 Sol (Low) judgments. The [extension protocol](protocol.md) defines the criterion for changing the paper before the additional model outputs were scored.

The final report presents the [20-commit study](../project-20/test-reserve/README.md). This directory preserves the extension and its original decision record.

## Combined native results

Coreutils 18 commits, Commons CSV 16 and Commons CLI 16. The fixed selector admitted 828 of 4,007 mutants, including 31 of the 76 confirmed positives. Every arm scheduled 32,710 of 129,838 eligible mutant–test executions.

| Test order | Mutants found / 31 | Witnesses reproduced / 906 | Wrong reuse / comparable skipped |
| --- | ---: | ---: | ---: |
| Fixed test-ID hash | 28 | 214 | 677 / 92,172 (0.73%) |
| Parent kill / reach | 11 | 95 | 752 / 91,683 (0.82%) |
| Grouped patch overlap | 25 | 450 | 455 / 92,437 (0.49%) |
| Individual patch overlap | 25 | 428 | 482 / 92,622 (0.52%) |
| Qwen3-8B, per-mutant group grades | 28 | 203 | 694 / 92,153 (0.75%) |
| Qwen3-8B, shared file ranking | 28 | 198 | 692 / 92,236 (0.75%) |
| GPT-6.2 Sol (Low), shared file ranking | 31 | 521 | 343 / 92,376 (0.37%) |

| Direct scorer | Requests | Input tokens | Output tokens | Inference spans, sum (s) | Native time, sum by commit (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-8B | 515 | 1,028,802 | 14,798 | 39.4 | 1148.5 |
| GPT-6.2 Sol (Low) | 515 | 7,474,602 | 65,190 | 544.9 | 1153.2 |

The two inference spans exclude model loading and the gap between the two campaigns. Native times sum the original measured builds and reruns. The [pooled data and decision](combined.json) include reserve ablations, per-project results, grades and replay discrepancies. [Additional native observations](native.json.gz) and [model grades](model-grades.json.gz) accompany the [30-case receipts and scores](results.json).

**Decision.** The predeclared criterion passed. On the additional cases Sol found all three eligible positives and eight of 20 witness pairs, versus one and four for grouped overlap. Parent kill/reach found three and twelve, and individual overlap found one and ten. These witnesses occur on just two Coreutils commits. Across all 50, Sol gained witness pairs over grouped overlap on nine commits, tied on one informative commit and faced zero known selected witnesses on forty. All five fresh native policies matched the reference replay on every commit.

### How the main result changed from 20 to 50 commits

For GPT-6.2 Sol (Low), discovery within the fixed pool stayed at 100% (28/28 to 31/31). Pooled witness recovery changed from 57.90% (513/886) to 57.51% (521/906), a decrease of 0.395 percentage points (using the unrounded rates). Grouped overlap went from 50.34% to 49.67%, so Sol's pooled advantage increased from 7.56 to 7.84 points. Its 343 incorrect reuse decisions stayed constant while the comparable skipped pairs grew from 41,224 to 92,376, lowering the rate from 0.83% to 0.37%.

Giving each commit with a known witness equal weight, Sol's mean within-commit witness recovery moved from 84.23% (8 informative commits) to 79.88% (10). Grouped overlap moved from 33.39% to 29.21%. Commits with zero known witnesses in the fixed pool have no defined recovery rate. Counting their executions in the workload, Sol reproduced 25.65 and 10.42 witness pairs per commit respectively.

## Reproduce from the saved executions

Use the CPU environment and dataset setup in the [original study](../project-20/test-reserve/README.md#reproduce). From the repository root:

```sh
study=docs/final-evaluation/project-20/test-reserve
for cohort in project-20 extension-30; do
    DELTAAGENTS_STUDY=$cohort python "$study/study.py" prepare
    DELTAAGENTS_STUDY=$cohort python "$study/study.py" restore
    DELTAAGENTS_STUDY=$cohort python "$study/evaluate.py" verify
done
python docs/final-evaluation/file-ranking-50/combine.py --verify
```

The verification rebuilds the source-only model inputs, checks every archived response against its prompt and settings, reconstructs the test schedules, and scores the recorded native observations. The final command checks the disjoint 20+30 partition against the full manifest and recomputes the pooled counts and adoption decision.

To run fresh judgments on the additional cases, follow the [native execution instructions](../project-20/test-reserve/README.md#run-fresh-model-judgments-and-native-tests) in a separate checkout. Export `DELTAAGENTS_STUDY=extension-30` in each shell and use `.local/datasets/mutation-selection/file-ranking-extension-30` as the work directory. The same scripts, prompt, model settings and tie rule handle both cohorts.
