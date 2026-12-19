<div align="center">

# DeltaAgents
### LLM-enhanced Commit-Aware Mutation Testing

**Mingyu Kim** · **Jeonghoon Park**<br>
UNIST · CSE524 · Fall 2026

</div>

[Final report](publication/DeltaAgents-Report.pdf) · [Presentation](publication/DeltaAgents-Presentation.pdf) · [Offline demo](publication/DeltaAgents-Demo.html) · [Reproduction guide](reproduction/README.md)

After a code change, which mutants and tests are worth running together? DeltaAgents ranks both, executes a small initial set of pairs, and uses observed changes in behavior to guide the remaining executions. Every method gets the same execution budget.

![DeltaAgents workflow from commit and parent outcomes through mutant and test filtering to execution and feedback](docs/deltaagents-pipeline.png)

## Results

The study covers **20 commits** from GNU Coreutils, Apache Commons CSV and Apache Commons CLI. Each method receives 14,038 execution slots. With GPT-6.2 Sol, DeltaAgents detected **40 of 59** known commit-relevant mutants in **99.1 seconds**. ReMT detected 8 in 75.7 seconds.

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

## Reproduce the published results

For a quick check of the submitted tables and figure data, run `python3 reproduction/verify_report.py` with Python 3.12. For a full CPU replay of saved model responses and test observations, use Linux and run the following commands. No GPU or API key is needed.

```sh
git clone --depth 1 https://github.com/hoonably/cse-archive.git
cd 'cse-archive/CSE524–advanced-software-engineering/DeltaAgents'
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r reproduction/requirements.txt
bash reproduction/run.sh main
```

[Reproduction guide](reproduction/README.md) covers the data sources, timing conventions, feedback study and PDF build. [Experiment code](src2/README.md) links each result to its implementation.

## Explore the project

- **Demo** · Download and open the [self-contained HTML](publication/DeltaAgents-Demo.html) in a browser. The [demo source](demo/hoon/) includes the three recorded cases and the report exhibits.
- **Report** · [ACM LaTeX source](report/final/final.tex) and [figures](report/final/figures/).
- **Data** · [Commit manifest](reproduction/main/manifest.json) and [dataset setup](datasets/).
- **Earlier work** · [Fixed-pool experiments](reproduction/main/), [supplementary analyses](reproduction/appendix/) and [research archive](archive/README.md).
