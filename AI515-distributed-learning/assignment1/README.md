# Assignment 1 · Federated Learning under Label Skew

Compares FedAvg, FedSAM, and SCAFFOLD on CIFAR-10 under IID and Dirichlet non-IID client partitions.

- [Assignment brief](docs/assignment.pdf) · [Submitted report](docs/report.pdf) · [Submitted notebook](src/assignment1.ipynb)
- [Supplementary experiment summary](results/final_summary.csv) and [round metrics](results/round_metrics.csv)

Open the notebook in Colab with a GPU runtime and run its cells in order. The supplementary runner evaluates multiple seeds separately from the submitted Colab run. From this directory, run it in a CUDA-enabled environment:

```sh
uv run --project src python src/run_experiments.py --gpus 0 --output-root experiment-output
```
