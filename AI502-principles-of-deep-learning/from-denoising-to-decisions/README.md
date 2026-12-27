<div align="center">

# From Denoising to Decisions
### Understanding Computational Redundancy in Cosmos Policy

**Jihye Kim** · **Jeonghoon Park**<br>
Ulsan National Institute of Science and Technology (UNIST) · Team DynaLite · AI502 · 2026

<a href="https://jeonghoonpark.com/from-denoising-to-decisions/"><img src="../../docs/projects/project-page-button.png" width="162" height="42" alt="Project Page"></a>

[Method](#method) · [Results](#results) · [Reproduce](#reproduce-the-results) · [Citation](#citation)

</div>

**Can a robot spend less time planning while considering just as many actions?** The reduced planner cuts denoising calls from **224 to 96** per decision. On 500 matched RoboCasa starts, median planning time fell from **2.80 s to 1.55 s (1.81×)**. The full planner succeeded on 306 starts and the reduced planner on 304.

![Side-by-side RoboCasa replay. Both robots move an onion into a microwave in 24 decisions. The reduced planner finishes first.](docs/demo/robocasa.gif)

*RoboCasa · Counter to microwave · Start 44 · 4× replay.* Both runs took 24 decisions. The clocks combine recorded planning delays with command execution at 20 Hz. The reduced planner finished this task in **56 s** versus **86 s** for the full planner. The 1.81× result above measures planning alone.

## Method

We use [Cosmos Policy](https://github.com/NVlabs/cosmos-policy) with a sequential planner. Each decision still compares **4 actions**, predicts **3 futures per action**, and draws **5 scores per future**. We change which denoising calls run inside each draw. The model weights stay fixed.

[![Figure 2. Generate and score actions, replay candidate schedules against a reference, then freeze the selected calls.](docs/figures/planner.png)](../../latex/from-denoising-to-decisions/figure/plots/fig01-stagewise-schedule.pdf)

1. **Compare motion.** Replay the same observation and noise. For action generation alone, compare corresponding proposals. When reducing future prediction or scoring, compare the paths of the actions that win. A large score change can leave the robot's path unchanged, while a small one can switch the winner.
2. **Search across stages.** Changing an action also changes what the planner predicts next. We extend [CliffStop](https://arxiv.org/abs/2612.02072)'s motion criterion to these dependent stages and reuse intermediate predictions across schedules. At the selected three-stage budget, just **1 of 72** placements with the same per-draw call counts met the [motion tolerance](results/figure-data/placement_control.json).
3. **Freeze and evaluate.** Select schedules on 20 observations from five tasks. Reuse each schedule on ten different tasks without searching during execution.

<a id="robocasa-results"></a>

## Results

Each schedule starts from the same 50 states per task. A, F and V count denoiser calls for action generation, future prediction and value scoring. Four H200s evaluate the four action proposals in parallel.

| Schedule | A / F / V | Calls | Median (s) | Speedup | Same winner | Gap (mm) | Success |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Full | 20 / 36 / 168 | 224 | 2.80 | 1.00× | 500/500 | 0.00 | 61.2% |
| Action | 8 / 36 / 168 | 212 | 2.68 | 1.04× | 437/500 | 0.31 | 59.4% |
| Future | 20 / 12 / 168 | 200 | 2.57 | 1.09× | 409/500 | 0.19 | 61.2% |
| Value | 20 / 36 / 68 | 124 | 1.83 | 1.53× | 404/500 | 0.19 | 59.8% |
| Action + Future | 12 / 12 / 168 | 192 | 2.48 | 1.13× | 401/500 | 0.32 | 60.2% |
| Action + Value | 12 / 36 / 72 | 120 | 1.78 | 1.57× | 406/500 | 0.29 | 60.8% |
| Future + Value | 20 / 12 / 64 | 96 | 1.55 | 1.81× | 339/500 | 0.32 | 60.8% |
| Action + Future + Value | 12 / 16 / 68 | 96 | 1.55 | 1.81× | 345/500 | 0.41 | 60.8% |

*Same winner* counts matching candidate indices at the first decision. *Gap* measures mean gripper path deviation over the first 16 commands. *Success* covers the entire rollout. Speedup uses unrounded median decision times.

**Two fewer successes, 40 different outcomes.** Compared with the full planner, the three-stage schedule gained 19 successes and lost 21. The paired difference was −0.4 percentage points (95% interval −2.8 to +2.0). These data do not establish equivalent performance.

**The same budget can lead to different decisions.** Both 96-call schedules succeeded 304 times, yet they disagreed on success for 34 starts. In a separate intervention on the first three tasks, we replaced only the first action where Value-only disagreed with the full planner. This recovered eight failed mug placements but also reversed two successes. [See Figure 6](docs/report.pdf#page=8).

**ALOHA replay.** On 165 recorded scenes, reducing value scoring alone cut median planning time from 2.96 s to 1.91 s with a mean wrist path gap of 0.39 mm. Physical task success was not evaluated.

## Reproduce the results

From the `from-denoising-to-decisions` directory, run the following with [uv](https://docs.astral.sh/uv/). No model download, GPU or simulator is required.

```bash
uv run --locked --project src/report/final/figure python src/analysis/verify.py
```

This command checks that all eight schedules share the same initial states, recomputes the table from [4,000 rollout records](results/paper/README.md), and checks the results against the paper data.

| Goal | Entry point |
| --- | --- |
| Inspect the selected denoising steps | [Schedule masks](results/figure-data/robocasa_joint_plans.json) · [Mask definitions](src/experiments/robocasa/planner/design.py) |
| Follow calibration and search | [Pipeline](src/experiments/robocasa/planner/pipeline.py) · [Single-stage](src/experiments/robocasa/planner/select_only.py) · [Joint](src/experiments/robocasa/planner/select_joint.py) |
| Study when decisions change | [Disagreement analysis](src/analysis/disagreement.py) · [Action intervention](src/experiments/robocasa/diagnostics/swap.py) |
| Regenerate plots and tables | [Figure guide](src/report/final/figure/README.md) · [Measurements](results/figure-data/) |
| Build the paper | Run `./src/report/final/build.sh` with pdfLaTeX and latexmk. [Source](../../latex/from-denoising-to-decisions/final.tex) |
| Run GPU experiments | [Pinned setup and commands](src/experiments/reproducing.md) · [RoboCasa](src/experiments/robocasa/) · [ALOHA](src/experiments/aloha/) |

The GPU launcher covers the initial 150 RoboCasa starts used for the intervention study. The released measurements include the subsequent 150- and 200-start batches. Model weights, simulator assets and full simulator traces are external.

## Citation

```bibtex
@techreport{kimpark2026denoising,
  title        = {From Denoising to Decisions: Understanding Computational Redundancy in {Cosmos Policy}},
  author       = {Kim, Jihye and Park, Jeonghoon},
  institution  = {Ulsan National Institute of Science and Technology},
  year         = {2026},
  url          = {https://jeonghoonpark.com/from-denoising-to-decisions/assets/report.pdf}
}
```

The experiments build on [Cosmos Policy](https://arxiv.org/abs/2601.16163), [CliffStop](https://arxiv.org/abs/2612.02072), [RoboCasa](https://robocasa.ai/) and [ALOHA](https://tonyzhaozh.github.io/aloha/). See the [bibliography](../../latex/from-denoising-to-decisions/references.bib) for the full references.
