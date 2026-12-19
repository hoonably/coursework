# Fixed-mutant test filtering on 50 commits

Parent-revision kill counts selected up to 20 mutants per commit. The common 828 mutants include 31 of the cohort's 76 confirmed relevant mutants. Each policy scheduled `ceil(eligible tests / 4)` tests per mutant, or 32,710 of 129,838 eligible pairs. All four policies rebuilt the post-change subjects and executed the selected tests. A native discovery requires the new original and mutant outputs to reproduce a stable witness from the archived reference.

| Test filter | Found / selected positives | Coreutils 12 | Other 49 commits | Witness pairs / 906 | Wrong reuse / comparable skipped (rate) | Decision time, summed | Total seconds, summed / median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent kill/reach | 11/31 | 1/19 | **10/12** | 95 | 752/91,683 (0.82%) | 0.25 s | 1,256.6 / 25.1 |
| Option/identifier overlap | 25/31 | **19/19** | 6/12 | **450** | **455/92,437 (0.49%)** | 1.51 s | **1,143.4 / 20.3** |
| Qwen3-8B, code only | **28/31** | **19/19** | 9/12 | 203 | 694/92,153 (0.75%) | 94.44 s | 1,341.4 / 27.1 |
| Fixed test-ID hash | **28/31** | **19/19** | 9/12 | 214 | 677/92,172 (0.73%) | **0.0055 s** | 1,183.2 / 23.2 |
| Uniform random, expected reference coverage | 27.64/31 | 18.99/19 | 8.65/12 | 226.77 | — | — | — |

The last row is analytical. For a mutant with T eligible tests, w stable witness tests and budget b, a uniform subset without replacement covers at least one witness with probability `1 − C(T−w,b)/C(T,b)`. Its expected number of witness pairs is `b·w/T`. Summing across the same mutants gives the two coverage expectations. The four native rows count freshly reproduced witnesses. Qwen and fixed hash confirmed 27 common mutants and one additional mutant each. The verifier also scores the frozen schedules for reference coverage to permit a like-for-like comparison with the uniform row.

**How the controls assign tests.** The lexical rule extracts distinct identifier-shaped words and CLI options from added and removed lines in the first 1,200 characters of the mutant file's diff. It folds case, strips leading option dashes and turns internal dashes into underscores. Each of Qwen's original test groups (up to eight tests) receives one point per distinct term shared with its family, member names, or representative source/input. Members inherit their group's score. Qwen and the lexical rule break ties by ascending SHA-256 of the UTF-8 string `sol-semantic-blind-v1filter/` followed by the test ID. Fixed hash uses that same order for the entire eligible inventory, so all mutants in a commit share the selected tests. Only the test IDs and budget are needed.

The lexical and fixed-hash controls were introduced after observing earlier results on this cohort. Their schedules for all 50 commits were frozen before either arm's own native scoring. The lexical and fixed-hash native campaigns each used six concurrent commit workers in separate runs. Each arm's total adds the same measured parent ranking time to its own decision and native build/test time. These timings start from prepared parent observations, with the Qwen model already loaded. Total differences include variation in build time and machine load.

## Verify with the tracked data

From the repository root, Python 3.12+ can check the results without models, native toolchains or dataset installation.

```bash
python3 docs/final-evaluation/fixed-filter-50/audit_filter_receipts.py verify
```

The verifier reconstructs the parent ranking, the fixed-hash order and the per-mutant budgets. It scores all four sets of stored native outcomes against the replicated observations in `datasets/cohort-50/observations.tar.gz`, checks the published project and sensitivity aggregates, and calculates the uniform expectations. `filter-receipts.json.gz` contains the frozen selected IDs, test lists, native outputs and measured arm scores. `results.json` contains per-commit and aggregate metrics, the arm-specific schedule digests and the number of commits on which each pair of arms won, tied, or lost. Each `uniform_expected` entry describes an analytical reference result. The native-only `arms` entries contain observed counts and measured times.

## How many witnesses remain at smaller test budgets?

We took the first `ceil(T × budget)` tests in each original ranked schedule, keeping all 828 mutant identities fixed. The 5% and 10% results replay tests from the 25% campaign using the recorded program outputs. Each included witness also appears in the replicated reference. The 25% endpoints recover the native results exactly. The smaller budgets have no separate runtime measurements.

| Tests per mutant | Scheduled pairs | Parent | Lexical | Qwen3-8B | Fixed hash | Uniform expectation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5% | 6,885 | 8 | 24 | 20 | **25** | 22.66 |
| 10% | 13,341 | 9 | 24 | **25** | **25** | 25.21 |
| 25% | 32,710 | 11 | 25 | **28** | **28** | 27.64 |

Counts are distinct mutants out of the same 31 selected positives. On Coreutils 12, the 5% budget covers the first six of 104 tests. For all five positives Qwen missed there, its first test using `--complement` was ninth and reproduced a witness. The 10% budget includes eleven tests. Across the other 49 commits, Qwen and fixed hash each covered six of twelve positives at both 5% and 10%.

To check how much a neutral ordering can vary, we replayed 100,000 uniformly shuffled global test-ID orders (seed 20261130). Each trial used one consistent order across all mutants and commits. The 10th–90th percentiles were 19–26, 23–27, and 26–30 discoveries at 5%, 10%, and 25%, respectively. These ranges describe order variation on the fixed cohort. Both Qwen and the published hash fall inside all three.

The following command verifies the replay against [the budget summary](budget-sensitivity.json) using the tracked inputs. Add `--write` to regenerate the summary.

```bash
python3 docs/final-evaluation/fixed-filter-50/replay_budgets.py
```

## Rerun the fixed-hash or lexical arm

Use the [pinned Python experiment environment](../archived-results.md#xgboost-replay) and the [native test setup](../../../src/history_selection/README.md#전체-실행), including the configured CoREBenchx build trees, JDK, and cached project dependencies. From the repository root:

```bash
python3 datasets/setup_50.py
python3 docs/final-evaluation/fixed-filter-50/run_lexical_filter.py run \
  --arm hash_only --fixed docs/final-evaluation/fixed-filter-50/filter-receipts.json.gz \
  --output .local/datasets/mutation-selection/fixed-hash-reproduction --workers 6
```

For lexical overlap, use `--arm lexical` and a separate output directory. An empty output directory starts a fresh native measurement. Reusing the same directory resumes the original run after verifying the saved decisions. The runner registers all schedules before scoring, executes one measured arm, reuses archived comparator measurements, and saves run registration, fresh observations, timing and aggregate results under the output directory.
