# Replay and evaluation

Start with [the CPU reproduction](../../README.md) if you want to verify the report or regenerate its plots. The GPU suite uses pinned inputs on two hosts with four GPUs each. The RoboCasa launcher runs the initial 150 starts. The two later batches are included in the released measurements only. One candidate occupies each GPU. Both replay workers and the simulator write per-case JSON atomically. ALOHA also writes raw EDM tensors. Budget at least 300 GiB of free space per host before starting the trace suite, plus room for model weights and simulator assets.

## Install the pinned runtime

1. Check out [NVIDIA Cosmos Policy](https://github.com/NVlabs/cosmos-policy) at `18a2accadf4e7a3531e56754102af5a24d2316da` in a dependency directory. Use its [setup instructions](https://github.com/NVlabs/cosmos-policy/blob/18a2accadf4e7a3531e56754102af5a24d2316da/SETUP.md) and its locked Python 3.10 CUDA environment. Install the ALOHA deploy dependencies into that environment if missing, including `draccus==0.11.6`, `json-numpy==2.1.1`, `fastapi==0.115.14`, and `uvicorn==0.34.3`.
2. Populate `HF_HUB_CACHE` with the revisions below and the upstream Predict2 tokenizer and base assets needed by the pinned loader. Follow the upstream instructions for access to gated weights. In the Hugging Face snapshot layout, the checkpoint, dataset statistics, and text embeddings for each checkpoint live together.

   | Asset | Revision |
   | --- | --- |
   | `nvidia/ALOHA-Cosmos-Policy` dataset | `948656f0c73cc817b90781076ab317dc8dbe41ef` |
   | `nvidia/Cosmos-Policy-ALOHA-Predict2-2B` | `68e3f927e98e464a954cc157fd0b37e65e185b45` |
   | `nvidia/Cosmos-Policy-ALOHA-Planning-Model-Predict2-2B` | `160f84b260b9a2f2f8807c8d5c6842fa4ca98c65` |
   | `nvidia/Cosmos-Policy-RoboCasa-Predict2-2B` | `4b2a04c80d97202f86127ebec80461e8016ec1dc` |

3. For ALOHA, set `PAPER_ROBOT_XML` to MuJoCo Menagerie's `aloha/aloha.xml` with SHA-256 `e4810a8ada3aeb7c245d524327e803657e9c8c980386041a6fef2c2ed99fe5bf`. The ALOHA preflight checks the fork-free NVIDIA deployment files, model assets, scene IDs, and one observation decode.
4. For RoboCasa, use the [upstream install instructions](https://github.com/NVlabs/cosmos-policy/blob/18a2accadf4e7a3531e56754102af5a24d2316da/ROBOCASA.md) with [the RoboCasa fork](https://github.com/moojink/robocasa-cosmos-policy) pinned to `edd9a328b3ec98050f42d194c1419307a79c4d87`, robosuite 1.5.1, MuJoCo 3.2.6, and working EGL. The recorded installation used the archived v0.2 kitchen assets from `Tej3/robocasa-v02-kitchen-assets` at `6710dc77871f283c94a06cf097be157c41bfe3e3`. It unpacked the kitchen assets under `robocasa/models/assets` and the Objaverse archive under its `objects` subdirectory. Keep the checkout's pinned fixture definitions. The launcher checks the upstream sampler, score code, evaluator, and cached checkpoint paths before starting.

## Stage both hosts

On both hosts, use the same archive revision and start inside the `from-denoising-to-decisions` directory. Pick a new workspace path on each host and stage a copy of the source. The stage command fails if the target already exists. It copies the source and small frozen inputs without launching GPU work.

```bash
export PAPER_RUNS="$HOME/from-denoising-to-decisions-reproduction"
uv run --locked --project src/report/final/figure python src/experiments/stage.py "$PAPER_RUNS"
export COSMOS_POLICY_ROOT=/absolute/path/to/cosmos-policy
export PAPER_ROBOT_XML=/absolute/path/to/aloha.xml
export PAPER_REMOTE_HOST=second-host
export PAPER_REMOTE_RUNS=/absolute/path/to/second-host/from-denoising-to-decisions-reproduction
export PAPER_GPU_IDS=0,1,2,3    # example on the first host. Choose available IDs on each host.
export PAPER_SEARCH_SLOTS=3
```

The role labels `juyu` and `uai` mean the first and second shard respectively. Set `PAPER_REMOTE_HOST` and `PAPER_REMOTE_RUNS` for your second host. The first host must be able to connect to the second over SSH using that address. Choose four unoccupied physical GPU indices on each host. The simulator can use a designated EGL device via `MUJOCO_EGL_DEVICE_ID`. If your installed Python is outside the upstream checkout, set `PAPER_PYTHON`. Extra package roots may be passed through `PAPER_EXTRA_PYTHONPATH`. Use workspace paths with no spaces for SSH and rsync transfers.

Install `g++` with OpenMP and `rsync` on both Linux hosts. The launcher checks the staged file hashes. Use the same staged directories to resume an interrupted run. Use fresh directories for changes to code, schedules or cohorts.

## RoboCasa

Run one command per host for each phase, starting with `preflight`. Set `ROLE=juyu` on the first host and `ROLE=uai` on the second. Preflight runs without GPU inference.

```bash
"$PAPER_RUNS/run.sh" "$ROLE" robocasa preflight
"$PAPER_RUNS/run.sh" "$ROLE" robocasa all
```

| Phase | Work | Output under `$PAPER_RUNS` |
| --- | --- | --- |
| `only` | Calibrate Action, Future and Value on 20 observations. Validate selected schedules and evaluate the reference and each reduction on 150 matched starts. | `robocasa/` |
| `joint` | After `only`, search the four mixed schedules and evaluate them on the same starts. Reuse the reference and single-stage logs. | `robocasa/joint/` |
| `all` | Run `only` and then `joint` on both hosts. | Both directories above |

[The queue](common/calibration.py) assigns the next pending job to the first free planner. Three planners share the four GPUs on a host during calibration. Each planner places one candidate on each GPU. Set `PAPER_SEARCH_SLOTS=1` or `2` if memory is limited. The extra planners close before direct validation and timing. Only the first host needs outbound SSH access to the second. The second host runs the CPU scan with `PAPER_SEARCH_THREADS` threads (default 32 for joint search).

The [protocol](robocasa/planner/protocol.py) separates five calibration tasks from the three evaluation tasks. Each host evaluates 75 starts. For each phase inspect `selected.json`, `status.json` and `summary.json`. The rollout files are `evaluation/<task>-<episode>/<mode>.json`. The two phases use separate result directories.

To import the joint results, copy `selected.json`, `panel.json`, `peer-panel.json` and `summary.json` from the second host's `robocasa/joint/` to a new directory. Under it, place the two hosts' `robocasa/joint/first-decision/` folders at `juyu/first-decision/` and `uai/first-decision/` respectively. Follow the [figure guide](../report/final/figure/README.md) to verify and load this directory.

## RoboCasa diagnostics

On the second host, collect all 20 `robocasa/calibration/` JSON/NPZ pairs and copy the two `robocasa/evaluation/` trees into `diagnostics/logs/` under the staged workspace. Keep the per-start folder names and the `robocasa/selected.json` from `only`. Run the diagnostics separately from timed rollouts.

```bash
"$PAPER_RUNS/run.sh" uai diagnostics edm
PAPER_GPU_IDS=2,3 "$PAPER_RUNS/run.sh" uai diagnostics swap
"$PAPER_RUNS/run.sh" uai diagnostics replay
```

The EDM trace uses four GPUs. The swap uses two available GPUs and replays the four proposal streams. At the first disagreement on each discordant start it substitutes the reference chunk, then resumes Value-only. The simulator check replays saved commands without model inference. [The CPU analysis](../analysis/disagreement.py) verifies the original traces and swaps. Run `uv run --locked --project src/report/final/figure python src/analysis/disagreement.py "$PAPER_RUNS/diagnostics"` to print the initial 150-start intervention measurements.

## ALOHA

Run preflight on both hosts. Each `run` below needs both hosts and a concurrent `coordinate` process in a second shell on the first host. Finish action calibration before starting single-stage replay. To use the frozen action grid in [the inputs](../../data/aloha/), skip the action run and its coordinator.

| Phase | Each host | Additional command on the first host |
| --- | --- | --- |
| Check | `"$PAPER_RUNS/run.sh" "$ROLE" action-calibration preflight` and `"$PAPER_RUNS/run.sh" "$ROLE" single-stage preflight` | — |
| Action search | `"$PAPER_RUNS/run.sh" "$ROLE" action-calibration run` | `"$PAPER_RUNS/run.sh" juyu action-calibration coordinate` |
| Future and Value search, then evaluation | `"$PAPER_RUNS/run.sh" "$ROLE" single-stage run` | `"$PAPER_RUNS/run.sh" juyu single-stage coordinate` |

The same three-slot queue operates inside calibration budgets. The first host writes `aloha-single/combined/summary.json`. Per-scene measurements live under `aloha-single/output/evaluation/` on each host. To remeasure the frozen reference tolerances, run `"$PAPER_RUNS/run.sh" "$ROLE" reference-redraws` separately. The ALOHA report compares the reference and three single-stage schedules.
