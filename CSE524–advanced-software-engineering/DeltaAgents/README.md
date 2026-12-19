<div align="center">

# DeltaAgents
### LLM-enhanced Commit-Aware Mutation Testing

**Mingyu Kim** · **Jeonghoon Park**<br>
UNIST · CSE524 · Fall 2026

[Report](publication/DeltaAgents-Report.pdf) · [Slides](publication/DeltaAgents-Presentation.pdf) · [Offline demo](publication/DeltaAgents-Demo.html) · [Method](#method) · [Results](#results) · [Reproduce](#reproduce-the-results) · [Citation](#citation)

</div>

**Which mutation tests should run after a code change?** Across 20 commits with matched execution budgets, DeltaAgents with GPT-6.2 Sol detected **40 of 59** known commit-relevant mutants in **99.1 s**. ReMT detected **8 of 59** in **75.7 s**.

[![Per-commit pair detection rates for DeltaAgents with Sol and ReMT across the 13 commits with known pairs.](docs/pair-detection-by-commit.png)](publication/DeltaAgents-Report.pdf#page=3)

*Across the 13 commits with known pairs, DeltaAgents with Sol won 8 comparisons, tied 3, and lost 2.*

## Method

Given a commit and the parent’s test outcomes, DeltaAgents prioritizes mutants and tests that may interact with the change. It executes a small initial set of pairs, then uses the observed outcomes to guide which candidates receive the remaining execution budget.

![DeltaAgents workflow from commit and parent outcomes through mutant and test filtering to execution and feedback](docs/deltaagents-pipeline.png)

## Results

GNU Coreutils, Apache Commons CSV, and Apache Commons CLI contribute 20 commits. Each method receives 14,038 execution slots.

| Model | Approach | Mutants / 59 | Recall | Pairs / 1,153 | Pair detection rate | Time (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Model-free | ReMT | 8 | 13.56% | 83 | 28.85% | 75.7 |
| | Patch word overlap | 24 | 40.68% | 446 | 19.72% | **69.6** |
| | REPiR | 26 | 44.07% | 415 | 34.37% | 71.0 |
| Qwen3-8B | Group scoring | 26 | 44.07% | 213 | 18.97% | 99.6 |
| | DeltaAgents | 16 | 27.12% | 211 | 25.41% | 120.8 |
| GPT-6.2 Sol | Group scoring | 28 | 47.46% | 280 | 40.36% | 155.3 |
| | DeltaAgents | **40** | **67.80%** | **459** | **63.97%** | 99.1 |

Recall counts each relevant mutant once. Pair detection rate averages the fraction of relevant mutant–test pairs detected on each of the 13 commits with known pairs. Time covers the full batch of 20 commits.

## Reproduce the results

From the DeltaAgents directory on Linux with Git and Python 3.12 or newer:

```bash
bash reproduction/run.sh main
```

The CPU replay reconstructs schedules and checks all seven rows of the submitted Table 2 against the recorded model responses, test observations and timing measurements. [Reproduction guide](reproduction/README.md) · [Commit manifest](reproduction/main/manifest.json)

Download the [self-contained demo HTML](publication/DeltaAgents-Demo.html) and open it in a browser to view the recorded cases and report exhibits offline.

## Citation

```bibtex
@techreport{kimpark2026deltaagents,
  title        = {{DeltaAgents}: {LLM}-enhanced Commit-Aware Mutation Testing},
  author       = {Kim, Mingyu and Park, Jeonghoon},
  institution  = {Ulsan National Institute of Science and Technology},
  year         = {2026},
  url          = {https://github.com/hoonably/cse-archive/blob/main/CSE524%E2%80%93advanced-software-engineering/DeltaAgents/publication/DeltaAgents-Report.pdf}
}
```
