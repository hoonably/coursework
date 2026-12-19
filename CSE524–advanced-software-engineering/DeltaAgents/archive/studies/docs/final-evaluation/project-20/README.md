# Project comparison on 20 selected commits

The [final report](../../final.pdf) compares [file-shared and mutant-specific test rankings](test-reserve/README.md) on the 20 study commits. The tables below show the earlier upstream and baseline experiments on the same commits.

Cases were chosen after inspecting the original results for differences in discovery, ranking, or cached-outcome reuse. Upstream results retain the feedback available before each evaluated commit.

1,488 candidate mutants · 59 confirmed positives · 14,038 scheduled mutant–test pairs per condition

## Test execution and rolling feedback

| Model | Context | Found / selected positives | Wrong reuse | Input tokens | Stage time |
| --- | --- | --- | --- | --- | --- |
| Qwen3-8B | Local | 17/20 | 315/40,288 (0.78%) | 2,411,101 | 12.8 min |
| Qwen3-8B | Local + compiler paths | 19/22 | 327/40,583 (0.81%) | 2,717,076 | 12.6 min |
| GPT-6.2 Sol (Low) | Local | 24/24 | 224/40,691 (0.55%) | 7,298,223 | 36.0 min |
| GPT-6.2 Sol (Low) | Local + compiler paths | 25/25 | 142/40,693 (0.35%) | 7,620,602 | 39.9 min |

Stage time sums measured stages for the selected commits. It excludes graph compilation and model startup.

With each model’s local choices held fixed, adding parent test history and earlier feedback to the filter changed observed discoveries from 15 to 17 (Qwen, 20 selected positives) and from 24 to 24 (Sol, 24 selected positives). After dataset setup, run `python docs/final-evaluation/project-20/replay_history_filters.py` to re-score those native observations.

## Independent ranking

Hit counts are out of 59 confirmed positives. Mean Recall@1–20 weights each commit with confirmed positives equally.

| Model | Context | Mean Recall@1–20 | Hits@5 | Hits@10 | Hits@20 | Hits@50 |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3-8B | Local | 36.8% | 9 | 15 | 18 | 44 |
| Qwen3-8B | Local + compiler paths | 42.2% | 9 | 14 | 22 | 46 |
| GPT-6.2 Sol (Low) | Local | 54.4% | 12 | 21 | 27 | 43 |
| GPT-6.2 Sol (Low) | Local + compiler paths | 51.1% | 12 | 17 | 24 | 44 |

## Earlier fixed-mutant controls

| Schedule | Witness pairs | Distinct mutants found | Wrong reuse |
| --- | --- | --- | --- |
| Patch overlap | 446/886 | 24/28 | 437/41,233 (1.06%) |
| Fixed test-ID order | 210/886 | 27/28 | 669/41,182 (1.62%) |
| Qwen3-8B filter | 197/886 | 26/28 | 686/41,165 (1.67%) |
| Parent kill/reach | 83/886 | 8/28 | 750/41,131 (1.82%) |

## Historical fault revelation

Verified triggers on 17 of the 20 commits. Each ranking uses 100 test-selection repetitions and up to 100 mutant inspections. Bounds reflect unresolved trigger outcomes.

| Model | Context | Detection at 100 | Median APFD@100 |
| --- | --- | --- | --- |
| Qwen3-8B | Local | 29.1%–45.5% | 0.0%–0.0% |
| Qwen3-8B | Local + compiler paths | 30.3%–46.5% | 0.0%–0.0% |
| GPT-6.2 Sol (Low) | Local | 34.4%–50.2% | 0.0%–70.5% |
| GPT-6.2 Sol (Low) | Local + compiler paths | 32.6%–49.2% | 0.0%–0.0% |

Run `python3 docs/final-evaluation/project-20/replay_faults.py` to recompute the fault replay.

## Selected commits

| Project | Case | Commit |
| --- | --- | --- |
| Coreutils | 12 | 7380cf792aa35b9328519c5f374036d5260704cb |
| Commons CSV | Csv-10 | 1282503fb97d621b4225bd031757adbfada66181 |
| Commons CLI | Cli-30 | 324b7f901b91614927926a5bab1d9e0e2325f018 |
| Commons CLI | Cli-37 | 1bf9e6c551b6a2e7d37291673a1ff77c338ce131 |
| Coreutils | 3 | 3e466ad05181d95057e6612ff11059c91396cd0e |
| Coreutils | 21 | ae5717158f1b9f31b986b0f4416582684039ec55 |
| Coreutils | 11 | 2e636af1ef3f6a5ef872bdd2297dd25198c69395 |
| Commons CSV | Csv-16 | f368f64fa7f9acdcc01084f676e8b9c2b86f946e |
| Coreutils | 13 | 84457c491e775f664a1c33274cd2c5acadb5be73 |
| Commons CLI | Cli-38 | ac2a1c85616f0140418de9190389fe7b80296c39 |
| Coreutils | 2 | 20c0b8701fda7e34f3a2f944d795da487274cf10 |
| Commons CLI | Cli-25 | 6a585453d385449dc23d90479488f92f02cd6b83 |
| Coreutils | 7 | 77f89d014be68e42de5107aee0be95d18ee1735c |
| Commons CSV | Csv-14 | 190390bf5dd83d6137ca3045902fcecbeafa3227 |
| Commons CLI | Cli-40 | b0024d482050a08efc36c3cabee37c0af0e57a10 |
| Coreutils | 9 | 6c5f11fbfe56e4fa717953cdc3166d09fd8fd2ea |
| Coreutils | 8 | 3786fb6de3918692675287953825ef623bcff9b6 |
| Commons CLI | Cli-28 | 3433f467554985a6bd9bf530a4810376be6fe250 |
| Commons CLI | Cli-39 | 0b453953fa5f55cf2e8fd034d4d55972deb7647a |
| Commons CSV | Csv-1 | de1838ea067f3fbc4c7c21b9eeae077c739ecb73 |

Run `python3 docs/final-evaluation/project-20/summarize.py` from the repository root to regenerate the tables from the pinned commit list.
