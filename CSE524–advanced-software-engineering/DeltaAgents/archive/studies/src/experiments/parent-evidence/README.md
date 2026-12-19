# Exploratory test scheduling on the report cohort

Use an archive checkout as described in the archive index. The main per-mutant protocol and parent-status ablation are documented in the report reproduction index.

## Qwen ordering fusion

All five schedules use the 349-mutant main pool and the same 14,038 native pair budget. They reuse the original Qwen file grades and the later Qwen parent-status grades. No fit or per-commit parameter selection is performed. The prior study outcomes on these 20 commits were already known at design time, so this is an exploratory comparison.

- **Qwen scores alone:** convert file and mutant grades to within-order midrank percentiles so ties carry equal weight. Rank by the sum of those percentiles.
- **Static scores alone:** combine the top-budget grouped patch-overlap and REPiR-style retrieval lists with reciprocal rank fusion (equal weights, smoothing constant equal to the mutant's test budget).
- **Combined schedule:** take the first three quarters of the budget, rounded down, from the static order. Fill the remaining slots from the Qwen fusion order, skipping already scheduled tests.
- **Single-score controls:** keep the same static prefix and fill remaining slots from only the file grades or only the mutant grades. All model-based fusion ties use the common file/test hash. These policies test whether the second model input is worth evaluating.

From the repository root with the prepared study inputs and Qwen receipts:

```sh
runner=src/experiments/parent-evidence/qwen_hybrid.py
for stage in prepare run score; do
  "$python_bin" "$runner" "$stage"
  "$python_bin" "$runner" "$stage" --marginal
done
```

The preparation stage locks schedules before each new native experiment. The scoring stage preserves per-commit counts, native observations, schedule digests and any differences from stable-reference replay.

The **four-test comparison** followed the initial fusion results. Qwen receives the file patch and four test descriptions. Two hash-based groupings expose tests to different opponents; forward and reversed presentations reduce position effects. The ranking uses A–D next-token logits averaged over the two presentations, then scores how many competitors each test outranks. It uses no downstream outcomes. `choice_file` uses these grades directly. `choice_static` combines the resulting top-budget list with overlap and retrieval by equal-weight reciprocal rank fusion. `choice_hybrid` first combines the comparison grades and archived mutant-specific grades by tied midrank, then uses the same three-source fusion. This follow-up changes both elicitation and aggregation, so compare the three arms within this round.

```sh
choice=src/experiments/parent-evidence/qwen_choice.py
"$python_bin" "$choice" prepare
CUDA_VISIBLE_DEVICES=0 "$python_bin" "$choice" predict --shard 0 &
first_worker=$!
CUDA_VISIBLE_DEVICES=1 "$python_bin" "$choice" predict --shard 1 &
second_worker=$!
wait "$first_worker" && wait "$second_worker" &&
  "$python_bin" "$choice" freeze && "$python_bin" "$choice" run && "$python_bin" "$choice" score
```

The final **cutoff-tie** controls retain every test strictly above the cutoff in the four-test file order. Within the tie at the cutoff, `tie_break` uses mutant grades, whereas `tie_half` keeps half of the tied slots in the original order before reranking the rest. Exact archived mutant packets determine the grades; the subset's token accounting describes the packets needed if requested separately. It excludes model startup and does not measure fresh service latency. After the choice predictions, run `freeze --boundary`, `run --boundary` and `score --boundary` with the choice script.

Two follow-ups use decisions that are available from either model. Run
`"$python_bin" src/experiments/parent-evidence/history_gate.py qwen8` to freeze
and execute a file/text anchor and its parent-gated refinement. A mutant
with a confirmed kill on the parent may reorder the final quarter of its
budget using individual grades. Run
`"$python_bin" src/experiments/parent-evidence/choice_votes.py` after collecting
the four-test Qwen decisions to compare a file order based solely on the
winning letters against a variant that resolves cutoff ties in favor of
individual grades of 9. These are exploratory comparisons on the same cohort.

### Three-round test selection

The Qwen3-8B follow-up executes the same 14,038 mutant–test pairs per arm across 349 mutants and 20 commits, with a per-mutant limit of one quarter of the suite. It first runs the unchanged-by-mutation child binary on all 3,330 eligible commit–test inputs and compares their outputs with the parent. The initial order combines this observation with shared file comparisons, changed interface names, individual mutant grades, and test sensitivity on neighboring parent mutation sites. The clean-program executions are charged separately.

The scheduler commits one quarter, then one half, then all of each mutant's **allocated budget**. A mutant follows its initial shortlist until a paid execution exposes changed mutant behavior that still kills the mutant on the child. The scheduler can then replace tests using outcomes already observed on related inputs and related mutants. The chosen `witness_weighted` arm gives an observed witness weight 1 and a changed kill status another 0.5. No future mutant output enters scheduling. A comparison with fixed pre-execution rankings changes the information available as well as the scheduling rule.

Run `pristine_delta.py qwen8` and `pristine_delta.py qwen8 --controls` after collecting the four-way file grades and archived individual grades, then run `guarded_rounds.py qwen8 pristine` with the model environment's Python. Substitute `file`, `individual`, or `text` for `pristine` for matched controls. The result JSON contains counts and native replay discrepancies. The rounds archive and audit record the exact ordered phases, paid observations, witness confirmations, and substitutions. This is an exploratory comparison on the original selected cohort.

For the matched GPT-6.2 Sol (Low) run, `sol_guard_queue.py pristine --method three-round --workers 12` collects isolated file decisions, reuses the previously recorded Sol individual grades and runs the native comparisons. Each file query receives the same patch and test options as the Qwen comparison. Sol returns a constrained letter in JSON; Qwen selects the highest-scoring permitted letter. The queue is resumable from its receipts under `.local/datasets/mutation-selection/parent-evidence-pilot/sol-choice-letters/`.
