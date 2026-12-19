# CoREBench dataset construction

`corebench` holds the upstream archives, the extracted CoREBench tests, the Coreutils revision history, and the local case manifests. The labeler writes post-TCE mutant rows and a matching source-site JSONL file for each qualifying commit. Both outputs are consumed by `llm_augmentation`.

## Historical builds and memory limits

The workspace uses the historical build artifacts from the official CoREBenchx image for compatibility headers and support archives. The compiler reads the exact target C source from the Git revision and links it against those archived support objects. The build script also restores the gnulib header version pinned by the source revision. Compare the rebuilt executables with the official CoREBench script before using them as an oracle.

MART, LLVM and the dependent libraries are under `../lib`. They run in a rootless filesystem, process and network namespace under WSL. The process can access the working directory and read the selected historical build and headers. The scoped runner sets a total process-tree memory cap of 4 GiB with zero swap and permits one MART scope at a time. The runner writes the cgroup limits, peak memory, OOM events, and GNU time report next to each output.

MART stores one preprocessed bitcode module and the post-TCE meta-mutants. The pairing stage uses `mart-utils` to materialize selected mutant IR only. The LLVM 11 build triggers a struct-return assertion in MART when generating whole-statement deletion and trap operators for `seq`. The local pilot filters those replacements and saves the resulting configuration beside each run.

The four-case entry point `bash ours/dataset_construction/prepare_pilot.sh ours/.corebench-work/new-pilot` applies comparison, constant and operand operators to documented functions, builds paired labels, and validates the LLM inputs offline. It writes `labeled/dataset`, `labeled/sites`, and `preflight.json` on successful completion. The cases are three `seq` regressions and one `ls` color regression. The original `od` candidate requires a 32-bit test environment.

## Run one case

Run from `src` under WSL. This example assumes the historical build tree and fixed executable are available under `corebench/historical-builds`. The temporary paths below must be new.

```bash
base=ours/.corebench-work/run-3786fb6d
bash ours/dataset_construction/build_subject.sh 3786fb6d cb5ff9de seq "$base/pre"
bash ours/dataset_construction/build_subject.sh 3786fb6d 3786fb6d seq "$base/post"
bash ours/dataset_construction/check_regression.sh 3786fb6d_76f606a9 "$base/pre"
bash ours/dataset_construction/check_regression.sh 3786fb6d_76f606a9 "$base/post"
```

The last command should exit 1 and the preceding command should exit 0. The packaged fixed executable should also return 0 under the official regression test.

```bash
export MART_PROFILE=pilot
export MART_SCOPE=ours/dataset_construction/corebench/cases/seq-pilot.mscope.json
bash ours/dataset_construction/mutate_subject.sh "$base/pre/seq.bc" "$base/pre-mart"
bash ours/dataset_construction/mutate_subject.sh "$base/post/seq.bc" "$base/post-mart"
bash ours/dataset_construction/finish_case.sh 3786fb6d_76f606a9 seq \
    "$base/pre" "$base/post" "$base/pre-mart" "$base/post-mart" "$base/case"
python3 -B -m ours.dataset_construction.label --plan "$base/case/case.json" --output "$base/labeled"
```

The construction report records the revisions, test outcomes, number of matched candidates, timeouts, and relevance class counts. A one-case output verifies dataset construction. A training dataset needs multiple chronological commits and both relevance classes. For multiple cases, repeat the `--plan` argument with each case descriptor.

## Ground truth and scope

A test kills a post-commit mutant when its exit status, stdout, or stderr differs from the post-commit original. It witnesses relevance when that same test also produces a different result on the matched pre-commit mutant. The labeler compares mutant 0 with each original to catch meta-mutant instrumentation differences. It omits inconclusive mutant pairs with a timeout or output-limit failure.

The mapper pairs unique matches at aligned unchanged source lines with the same column, enclosing function, and MART operator. That restricts this pilot to an auditable matched subset. The static baseline uses MART's available dependence and complexity outputs plus source change counts and distance to the changed lines. The test pool includes official CoREBench regression inputs, a subset of historical GNU Coreutils developer inputs, and a few additional color inputs for `ls`. The paper's KLEE and SeMu pools, original mapping artifacts, and complete feature implementation are beyond the local pilot.


## Second Static-only pilot

`prepare_fresh_static.sh` builds the four unused CoREBench cases `ae571715_a6a447fc`, `cfe1040c_f7f398a1`, `ec48bead_be7932e8`, and `3e466ad0_b54b47f9`. It requires the archived build inputs and the parent and post-commit source objects in the local repository. Run it from `src` in WSL. The official CoREBench regression scripts are checked against the three original versions before MART. The case manifests contain the input variants used to score the mutants. This run pairs source anchors and omits per-mutant LLVM diff materialization. Its site files contain paths and lines for the static feature extractor. The last two cases use narrower operator profiles to stay within the 4 GiB memory limit. The held-out case uses constant replacements and equality/inequality comparisons.

```bash
bash ours/dataset_construction/prepare_fresh_static.sh
```

Run the comparison from `src` in PowerShell. XGBoost uses the earliest three commits. The latest commit is held out. The evaluator reports Precision and Recall at a score threshold of 0.1 and median fault-revelation APFD over 100 repetitions with analysis budget 100.

```powershell
py -B -m ours.evaluation.fresh_static --dataset ours/.corebench-work/fresh-static/labeled/dataset --output ours/results/fresh-static-4-commits.json
```
