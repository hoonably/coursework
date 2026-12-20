<div align="center">

# Gradient Optimizer Study
### How Momentum, RMSProp, Adam, and AdamW Traverse Difficult Loss Landscapes

**Jeonghoon Park**<br>
UNIST · CSE303

<a href="https://jeonghoonpark.com/gradient-optimizer/"><img src="../../docs/projects/project-page-button.png" width="176" height="42" alt="Project Page"></a>

[Method](#method) · [Results](#results) · [Reproduce](#reproduce-the-results) · [Citation](#citation)

</div>

**Which optimizer reaches the target fastest when the landscape changes?** At a loss target of **10⁻⁶**, Momentum took **306 steps** in the Rosenbrock valley, versus **706** for Adam. On the plateau, Adam and AdamW reached the same target in **220 steps**, versus **549** for Momentum.

<p align="center">
  <img src="docs/figures/gifs/env1_zigzag_optimizer_comparison.gif" width="48%" alt="Animated optimizer comparison on an ill-conditioned zig-zag landscape">
  <img src="docs/figures/gifs/env3_rosenbrock_optimizer_comparison.gif" width="48%" alt="Animated optimizer comparison in the Rosenbrock valley">
</p>

*Ill-conditioned curvature (left) and the Rosenbrock valley (right). Each trace follows one optimizer across the same landscape.*

## Method

![The optimizer study matches starting points, compares Momentum, RMSProp, Adam and AdamW, and measures both time to loss targets and endpoint quality.](docs/figures/method-overview.png)

*The comparison uses shared starting seeds and landscapes to separate optimizer behavior from initialization.*

The four optimizers start from the same points on each landscape. **Momentum** accumulates a velocity from recent gradients. **RMSProp** scales the step in each coordinate by recent squared gradients. **Adam** combines first- and second-moment estimates, and **AdamW** applies weight decay separately from the gradient update.

We selected one setting per optimizer after testing candidate hyperparameters across the four public environments. We compare iterations to reach three loss thresholds and use final loss and distance to the minimum to check whether fast runs also finish close to the target. [Experiment design](docs/report.pdf#page=2)

## Results

Iterations to reach a loss of 10⁻⁶ under the selected settings. Lower is better.

| Optimizer | Zig-zag | Plateau | Rosenbrock | Noisy saddle |
| --- | ---: | ---: | ---: | ---: |
| Momentum | **290** | 549 | **306** | 368 |
| RMSProp | 1,751 | NR | NR | **243** |
| Adam | 994 | **220** | 706 | 255 |
| AdamW | 994 | **220** | 877 | 255 |

The report averages over seeds 0–99 after excluding the slowest seed. NR means fewer than 99 seeds reached the target. Vanilla gradient descent serves as the trajectory reference in the animations. [Report, Table 1](docs/report.pdf#page=2)

## Reproduce the results

Regenerate the trajectory GIFs and final snapshots from the project directory. The renderer writes both to `results/plots/`.

```bash
conda env create -f src/environment.yml
conda activate cse30301
python src/visualize.py
```

| Goal | Entry point |
| --- | --- |
| Inspect optimizer settings and landscapes | [Optimizers](src/student_optimizers.py) · [Public environments](src/public_envs.py) |
| Review the 100-seed target-reaching evaluation | [Report, Table 1](docs/report.pdf#page=2) · [Evaluation routines](src/optimization_core.py) |

## Citation

```bibtex
@techreport{park2026gradientoptimizers,
  title        = {Implementing and Tuning Gradient-Based Optimizers},
  author       = {Park, Jeonghoon},
  institution  = {Ulsan National Institute of Science and Technology},
  year         = {2026},
  url          = {https://github.com/hoonably/coursework/blob/main/CSE303-basic-math-for-ai/gradient-optimizer/docs/report.pdf}
}
```
