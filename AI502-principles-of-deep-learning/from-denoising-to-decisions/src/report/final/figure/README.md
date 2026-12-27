# Rebuilding the figures for From Denoising to Decisions

Run these commands in `src/report/final/figure`. The included measurement summaries are sufficient to rebuild the plots and the RoboCasa tables on a CPU. The ACL build uses Tectonic or latexmk.

```sh
uv run --locked python render_tables.py
uv run --locked python plot_figures.py
../build.sh
```

The scripts read measurements from the project and write tables to `sections/` and plots to `figure/plots/` in the [LaTeX source](../../../../../../latex/from-denoising-to-decisions/). The build writes `results/report-build/final.pdf` in the project directory.

Use `--only` with a name in the table for one plot. LaTeX supplies the subfigure letters and captions. The main diagram has a separate vector source.

| Figure | Plot name | Data in [results/figure-data](../../../../results/figure-data/) |
|---|---|---|
| 1. Planning cost and task score | `motivation` | `cosmos_policy_aloha.json`, `aloha_best_of_four.json`, `robocasa_evaluation.json` |
| 2. Shared checkpoint and paired replay | [Vector diagram](../../../../../../latex/from-denoising-to-decisions/figure/plots/fig01-stagewise-schedule.pdf) | `stagewise-method-spec.json`, `stagewise-method-scene.json` |
| 3. Call counts, speedup and success | `schedules` | `robocasa_evaluation.json` |
| 4. Denoising dynamics | `edm` | `robocasa_edm.json` |
| 5. Conditioning sensitivity | `conditioning` | `conditioning50.json` |
| 6. First divergence and action replacement | `first-divergence` | `first_divergence.json` |
| 8. Cumulative path gaps | `gap-distributions` | `robocasa_evaluation.json`, `gap_distributions.json` |
| 7. Calibration budgets | `calibration` | `robocasa_evaluation.json` |

Figure 1a pairs the two-task mean scores in [Cosmos Policy, Figure 7](https://openreview.net/pdf/2ed054bb4e6122ecbc757ad979ada03813e0dc2b.pdf#page=10) with the ALOHA inference times in [Appendix A.4.2](https://arxiv.org/html/2601.16163v1#A1.SS4.SSS2). Direct uses one H100. Model-based planning uses eight H100s and a rollout-refined world model and value function. Figure 1b stacks the full-schedule Action, Future and Value medians for both platforms on four H200s. The ALOHA row comes from the official mode in `aloha_best_of_four.json`. The solid end marks and numbers show independently measured median decision times, which can differ slightly from the sums of the stage medians. The dashed lines show the simulated or physical time covered by one complete action chunk, 50 commands at 25 Hz on ALOHA and 16 commands at 20 Hz in RoboCasa. The latter uses the [evaluation horizon](https://github.com/NVlabs/cosmos-policy/blob/18a2accadf4e7a3531e56754102af5a24d2316da/cosmos_policy/experiments/robot/robocasa/run_robocasa_eval.py#L183) and [environment frequency](https://github.com/moojink/robocasa-cosmos-policy/blob/edd9a328b3ec98050f42d194c1419307a79c4d87/robocasa/environments/kitchen/kitchen.py#L223).

Figure 6a compares Full with Future-only, Value-only and the jointly searched Future + Value schedule through the first different winner or termination. Figure 6b uses the same matched prefixes for Value-only, restricted to positive winning scores. Both use all ten tasks. Figure 6c shows terminal offsets for the eight lost mug placements in the three-task intervention study.

## Report data

To refresh the tables and plots, put `combined.json`, `evaluation-plans.json` and `summary.json` in one directory. Run the following before rendering. Each rollout root contains `Task-00/mode.json` files. Provide one copy of each matched trace across the roots.

```sh
uv run --locked python import_panels.py /path/to/panels
uv run --locked python import_disagreements.py /path/to/panels /path/to/extension500 /path/to/extension300 /path/to/original-singles /path/to/original-joint
```

To reproduce the last two columns of the offline selection table, merge the two servers’ disjoint scene directories into one cache directory, keeping the layout `<scene>/<action-mask>.json`. Run `uv run --locked python placement_control.py /path/to/cache`. The script fixes all per-draw depths, enumerates placements and checks the selected schedule against the optimum before writing `results/figure-data/placement_control.json`. These statistics use only calibration observations.

Success covers complete rollouts. The gripper gap uses the first 16 commands. Figures 4 and 5 use matched draws at 50 held-out observations. Run `uv run --locked python import_diagnostics.py /path/to/rc-diagnostics-1215/test` to rebuild both summaries from the paired diagnostic logs. Velocity traces extend to 0.02 and the numerical error uses the native floor of 4 with a 50-call reference.

## Editing Figure 2

Edit the geometry in `method_figure_figma.js` and equations in `prepare_method_figure.py`. Generate the Figma Plugin API script with `uv run --locked python prepare_method_figure.py > /tmp/from-denoising-to-decisions-method.js`. The script reuses four image fills in the final frame (74:2) in the original Figma document. Rename an existing frame of the same name before rebuilding. Export both the PDF and SVG to the paper’s `figure/plots/` directory as `fig01-stagewise-schedule`.

The four images show a RoboCasa `TurnSinkSpout` observation and three futures from the same action, camera and horizon. The shared checkpoint and full grids depict the sequential planner. The retained dots illustrate placements. Reported budgets come from measured runs.
