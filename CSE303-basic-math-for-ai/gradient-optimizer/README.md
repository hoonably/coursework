# Gradient Optimizer Study

*A controlled comparison of Momentum, RMSProp, Adam, and AdamW on two-dimensional loss landscapes.*

## Abstract

The study evaluates four adaptive and momentum-based optimizers against vanilla gradient descent. The public suite covers ill-conditioned curvature, plateaus, a Rosenbrock valley, and noisy saddle escape. Adam produced the lowest average robust score, with AdamW nearly tied; optimizer rankings still varied substantially by landscape.

## Evaluation

<p align="center">
  <img src="figures/gifs/env1_zigzag_optimizer_comparison.gif" width="47%" alt="Optimizer trajectories on the zig-zag landscape">
  <img src="figures/gifs/env3_rosenbrock_optimizer_comparison.gif" width="47%" alt="Optimizer trajectories on the Rosenbrock landscape">
</p>

Lower robust score is better.

| Optimizer | Mean robust score | Standard deviation |
|---|---:|---:|
| Adam | **0.1600** | 0.0813 |
| AdamW | 0.1603 | 0.0815 |
| Momentum | 0.2446 | 0.2312 |
| RMSProp | 0.3873 | 0.6443 |
| Vanilla GD | 1.8505 | 1.7982 |

## Reproduction

Run the commands from this directory.

```bash
conda env create -f src/environment.yml
conda activate cse30301
python src/visualize.py
```

The renderer writes new animations to `src/plots/gifs/` and final snapshots to `src/plots/final_figures/`. The selected visualizations used on this page are retained separately in `figures/`.

## Repository

| Path | Role |
|---|---|
| [`src/student_optimizers.py`](src/student_optimizers.py) | Momentum, RMSProp, Adam, and AdamW |
| [`src/optimization_core.py`](src/optimization_core.py) | Base optimizer, runner, and scoring logic |
| [`src/public_envs.py`](src/public_envs.py) | Four public landscapes |
| [`src/visualize.py`](src/visualize.py) | Trajectory and final-state renderer |
| [`src/environment.yml`](src/environment.yml) | Reproducible Conda environment |
| [`src/plots/`](src/plots/) | Destination for newly generated renderings |
| [`figures/`](figures/) | Selected figures and animations used in this page |

## Materials

[Report](report.pdf) · [Assignment specification](manual.pdf)
