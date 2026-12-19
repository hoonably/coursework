# Qwen3-8B and three model-free controls

[Scores by commit](scores.json) cover 20 commits, 1,488 candidates and 14,038 distinct test slots per run. The reference contains 59 relevant mutants and 1,153 relevant pairs. Pair detection rate gives each of the 13 commits with at least one reference pair equal weight. A missing outcome uses a slot and earns no credit. Only native observations count as discoveries.

## What was run

- ReMT ordering, patch word overlap, REPiR retrieval and Qwen group scoring all use the same 349 mutants, ordered by parent kill count, distance and ID. The names denote local implementations of the prioritization rules. The fixed selection contains 28 of the 59 positives.
- The earlier [agents variant](../qwen_agents.py) gives each mutant a score from its mutated method and the diff. It keeps up to 20 per commit. The test agent scores blocks of up to 32 tests per mutant and gives a fallback action for each skipped test. The first 18% of slots per commit, rounded down, provide observations. If a relevant pair is found, the feedback agent prioritizes those examples and the test agent scores the remaining tests again. Otherwise the first ranking fills the remaining slots. The mutant list stays fixed within the commit.
- All methods use the same portable source mutations. The experiment does not generate new MART mutants. Table 2 uses the four controls from this bundle and the separate [conditional run](../qwen-conditional/README.md) for Qwen DeltaAgents.
- Times sum elapsed phases across the full workload, using four independent local GPU servers and up to eight CPU workers. For Qwen the recorded inference times are combined with sequentially benchmarked native phases using the saved decisions. Loading the model, offline scoring and setup are excluded. Fresh runs may vary.

## Verify without inference

From the repository root, restore the evaluation inputs with `bash reproduction/run.sh main` and use the project Python environment. The verifier checks prompt digests for the three agents, reconstructs all five schedules and checks native outcomes against the stable reference.

```bash
export DELTA_RUN_DIR="$(mktemp -d)"
tar -xzf src2/qwen-study/runs.tar.gz -C "$DELTA_RUN_DIR"
python src2/qwen_verify.py
cmp "$DELTA_RUN_DIR/scores.json" src2/qwen-study/scores.json
```

## Run again

Use the [native toolchain](../ROUND_STUDY.md), four GPUs, vLLM on PATH and a local snapshot of Qwen/Qwen3-8B. The script uses ports 19340–19343 on loopback and does not call the Sol API.

```bash
python datasets/setup_50.py --cohort 20
python reproduction/main/project-20/test-reserve/study.py prepare
export QWEN_MODEL=/path/to/Qwen3-8B
DELTA_RUN_DIR="$(mktemp -d)" bash src2/run_qwen.sh
```
