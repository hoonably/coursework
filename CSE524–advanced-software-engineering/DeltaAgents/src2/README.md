# DeltaAgents experiments

Start with the [final report guide](../reproduction/README.md). Run `bash reproduction/run.sh main` to verify the saved decisions and measurements on CPU.

- **Table 2** · [Model-free and Qwen group controls](qwen-study/README.md), [Sol group control](ROUND_STUDY.md), [Qwen DeltaAgents](qwen-conditional/README.md) and [Sol DeltaAgents](sol-conditional/results.json).
- **Table 3** · [Six feedback inputs](context-study/README.md).
- **Earlier experiments** · [Two-round baselines](ROUND_STUDY.md) and [pilot runs](PILOT.md).

## Earlier two-round pilot

This is a separate experiment. The earlier presentation fixes the mutant pool and ranks tests once per changed file. The interactive demonstration can change both selections. Here both agents rank again after receiving a third agent's advice.

## Comparison

- Use the same 20 commits and per-commit execution budgets as the report. Each round selects up to 20 mutants from all candidates. The two rounds split the original per-mutant allowance (floor, then remainder). A previously executed pair cannot consume budget twice.
- Rank mutants from the diff, operator, file, function and a source excerpt. Large candidate sets use batches of 68 followed by a shortlist. The test agent ranks tests separately for each selected mutant from test descriptions and parent kills. Descriptions and source excerpts are truncated for context limits. Invalid, repeated or missing IDs are filled in fixed, label-independent order. The fill count includes both mutant and test IDs.
- Feedback sees only the first round's chosen pairs, using archived native outcomes as a simulator. It receives equality codes for the four observations, with missing observations marked unknown. The second round cannot see unqueried results. A separate CPU pass reruns the union of both schedules against the changed program.
- This scales the demo's selection loop to a fixed budget. It does not score predictions for skipped cells or enforce the slides' 20 percent mutant cutoff. Its two rounds can cover more distinct mutants than the original single round. It is not a controlled ablation of feedback alone.
- Compare all arms against the same **full** candidate pool. Commit means include only commits with at least one known witness in that pool. The presentation's 28 selected positives and original mean are conditional on its smaller fixed set. Never compare that mean directly to the expanded evaluation.
- A scheduled pair can return no usable observation. Count only confirmed witnesses. CPU verification time excludes model inference, and the batched, cached experiment is not an end-to-end latency benchmark.

## Results

Each row schedules 14,038 distinct mutant–test pairs across 20 commits. The denominator includes all 1,488 mutant candidates. Mean recall gives equal weight to the 13 commits with known witnesses.

| Model | Selection | Relevant mutants / 59 | Witnesses / 1,153 | Mean recall |
|---|---|---:|---:|---:|
| GPT-6.2 Sol (Low) | Report, rescored | 28 | 513 | 48.87% |
| GPT-6.2 Sol (Low) | Two rounds | 26 | 262 | 54.65% |
| Qwen3-8B | Report, rescored | 27 | 194 | 19.19% |
| Qwen3-8B | Two rounds | 20 | 84 | 15.14% |

Sol found witnesses on Coreutils 3 and 11 where the original schedule found none, but lost 259 witnesses on Coreutils 12 alone. That tradeoff explains how the mean can rise while the total falls. Keep the original report as the primary comparison.

After validation, deterministic completion supplied 111 of Sol’s test slots and 2,723 of Qwen’s. The Qwen result therefore depends substantially on the fallback. Some long responses failed to parse. We resumed unfinished Qwen batches with `--repair` (schema-constrained lists), then used `--repair --compact` for the remaining CLI-25 test requests to bound whitespace. Completed decisions stayed fixed. The stored decisions are the authoritative record for this mixed decoding run.

Native verification agreed with the archived observations on all 13,445 comparable Sol pairs and all 13,447 comparable Qwen pairs. Three Qwen-selected CLI-25 mutants returned execution errors on both attempts. CLI-25 has no known witnesses, so the errors do not alter the confirmed counts. The cause remains unresolved. Unavailable outcomes are unknown.

## Reproduction

From the repository root, first follow the main study setup and run `bash reproduction/run.sh main` to restore the reference observations and baseline schedules. Use the project Python environment with the native dependencies. All outputs are private under `.local/src2/`.

```sh
python src2/receipts.py restore
python src2/score.py
```

For a fresh run use an empty output directory. The Sol run incurs API charges. Use the server-side key at `~/.config/openai/api-key` and a local Qwen3-8B vLLM server on port 18281 with model alias `qwen` and at least 32k context. Do not run the restore command before fresh inference.

```sh
python src2/run.py sol 3
python src2/run.py qwen8 16
python src2/verify.py
python src2/score.py
```

The model workers reuse completed calls only if the prompt digest matches. The verification worker skips previously verified schedules and waits up to 30 minutes for new ones. Use separate output directories for independent reruns.
