# VSCO

*A variance-scaled confidence-overlap strategy for stochastic multi-armed bandits.*

## Abstract

VSCO combines empirical uncertainty with confidence-overlap pruning to allocate pulls toward plausible optimal arms. A short horizon-aware warm-up stabilizes the empirical mean and variance estimates before pruning begins. On the five public environments, the method achieved substantially lower average regret than the strongest baseline selected separately for each environment.

## Method

- Scale exploration bonuses with empirical arm variance.
- Remove arms whose confidence intervals no longer overlap the leading arm.
- Adapt the warm-up budget to short evaluation horizons.
- Retain empirical mean and variance estimates throughout the run.

## Results

<p align="center">
  <img src="figures/public_horizon_average_regret.png" width="47%" alt="Average regret across evaluation horizons">
  <img src="figures/public_h10000_regret_curves.png" width="48.5%" alt="Regret curves at horizon 10000">
</p>

| Aggregate | VSCO | Best baseline per environment |
|---|---:|---:|
| Mean regret | **9.375** | 52.817 |

Detailed per-environment plots are available in [`src/plots/`](src/plots/).

## Reproduction

Run the commands from this directory.

```bash
conda env create -f src/environment.yml
conda activate vsco
python src/evaluate_public.py
python src/plot_regret.py
```

## Repository

| Path | Role |
|---|---|
| [`src/algorithms_vsco.py`](src/algorithms_vsco.py) | Proposed policy |
| [`src/algorithms_baseline.py`](src/algorithms_baseline.py) | Greedy, epsilon-greedy, and softmax baselines |
| [`src/bandit_core.py`](src/bandit_core.py) | Environment and evaluation utilities |
| [`src/public_envs.py`](src/public_envs.py) | Public bandit environments |
| [`src/environment.yml`](src/environment.yml) | Reproducible Conda environment |
| [`src/plots/`](src/plots/) | Generated per-environment regret curves |
| [`figures/`](figures/) | Summary figures |

## Materials

[Report](report.pdf) · [Assignment specification](manual.pdf)
