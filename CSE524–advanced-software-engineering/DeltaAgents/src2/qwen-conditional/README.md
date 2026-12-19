# Conditional feedback with Qwen3-8B

This run ports the conditional Sol policy to four local Qwen3-8B servers. The prompt text for each of the 40 first-round rankings matched the corresponding archived Sol input by SHA-256. Each commit gets separate mutant and test rankings. The initial observations determine whether to request feedback and both rankings again. Without a relevant pair, the remaining slots use the initial rankings and observed outcomes. The original selection and allocation code is in `compact.py`, `history_context.py` and `capped.py`.

The 20 commits have 59 known relevant mutants and 1,153 relevant pairs. Each method schedules 14,038 pairs. Only pairs confirmed by native runs count. Pair detection rate weights each of the 13 positive commits equally. Elapsed time sums four batch phases with eight workers, including model retries and excluding server startup and offline scoring.

## Verify offline

Restore the benchmark with `bash reproduction/run.sh main` and use the project Python environment. From the repository root run

```bash
export QWEN_CONDITIONAL_DIR="$(mktemp -d)"
tar -xzf src2/qwen-conditional/runs.tar.gz -C "$QWEN_CONDITIONAL_DIR"
python src2/qwen_conditional.py verify
cmp "$QWEN_CONDITIONAL_DIR/results.json" src2/qwen-conditional/results.json
```

## Fresh local run

Prepare the native test dependencies described in [ROUND_STUDY.md](../ROUND_STUDY.md). Start the four local vLLM servers as in [run_qwen.sh](../run_qwen.sh) on ports 19340–19343 with the served name `qwen`. Use an empty output directory.

```bash
QWEN_CONDITIONAL_DIR="$(mktemp -d)" python src2/qwen_conditional.py run
```

Qwen uses non-thinking JSON generation with up to 1,024 output tokens. Invalid lists are retried with a schema that constrains the candidate IDs and list length. The model still supplies the order. The Sol backend used low reasoning effort, Fast service and a 5,000-token output limit. The two backends share the decision policy and budget, with separate model outputs and resulting test observations.
