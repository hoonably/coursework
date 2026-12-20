<div align="center">

# VSCO
### Variance-Scaled Confidence Overlap for Multi-Armed Bandits

**Jeonghoon Park**<br>
UNIST · CSE303

<a href="https://jeonghoonpark.com/vsco/"><img src="../../docs/projects/project-page-button.png" width="176" height="42" alt="Project Page"></a>

[Method](#method) · [Results](#results) · [Reproduce](#reproduce-the-results) · [Citation](#citation)

</div>

**Which arms are still plausible winners?** VSCO uses observed reward variance to guide exploration and drops arms whose confidence intervals no longer overlap the leader. At **10,000 rounds** on five public environments, it reduced mean regret from **52.817 to 9.375 (82.2%)** against the best baseline selected separately for each environment.

![Mean cumulative regret across public horizons for VSCO, Greedy, epsilon-greedy, and Softmax.](docs/figures/public_horizon_average_regret.png)

*Five public bandit environments. Lower cumulative regret means fewer pulls spent on suboptimal arms.*

## Method

![VSCO warms up each arm, estimates variance-scaled confidence, and only scores the leader and other arms whose upper bounds overlap the leader’s lower bound.](docs/figures/method-overview.png)

*A walkthrough of one decision after warm-up. Overlap is checked again after the next observation.*

- Scale exploration bonuses with empirical arm variance.
- Remove arms whose confidence intervals no longer overlap the leading arm.
- Adapt the warm-up budget to short evaluation horizons.
- Retain empirical mean and variance estimates throughout the run.

## Results

Each environment uses seeds 0–9. VSCO had the lowest regret in all five. The report also evaluates 50 random seeds.

| Aggregate | VSCO | Best baseline per environment |
|---|---:|---:|
| Mean regret | **9.375** | 52.817 |

![Regret curves for each public environment at 10,000 rounds.](docs/figures/public_h10000_regret_curves.png)

Detailed per-environment plots are available in [`results/plots/`](results/plots/).

## Reproduce the results

Run the public 10,000-round benchmark and regenerate the regret plots from the VSCO directory.

```bash
conda env create -f src/environment.yml
conda activate vsco
python src/evaluate_public.py
python src/plot_regret.py
```

| Goal | Entry point |
| --- | --- |
| Compare the policies | [VSCO](src/algorithms_vsco.py) · [Baselines](src/algorithms_baseline.py) |
| Inspect the evaluation | [Public environments](src/public_envs.py) · [Per-environment curves](results/plots/) |
| Read the experiment specification | [Assignment](docs/assignment.pdf) |

## Citation

```bibtex
@techreport{park2026vsco,
  title        = {A Variance-Scaled Confidence-Overlap Strategy for Multi-Armed Bandits},
  author       = {Park, Jeonghoon},
  institution  = {Ulsan National Institute of Science and Technology},
  year         = {2026},
  url          = {https://github.com/hoonably/coursework/blob/main/CSE303-basic-math-for-ai/VSCO/docs/report.pdf}
}
```
