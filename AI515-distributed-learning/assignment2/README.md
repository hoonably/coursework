# Assignment 2 · Personalized Federated Learning under Label Skew

Compares FedAvg, FedBABU, and Hessian-Free Per-FedAvg on CIFAR-10 by measuring global accuracy and held-out client performance after local adaptation.

- [Assignment brief](docs/assignment.pdf) · [Submitted report](docs/report.pdf) · [Submitted notebook](src/assignment2.ipynb)
- [Analysis notebook](src/analysis.ipynb) · [Exported metrics](results/seed42-alpha0p5/) · [Report figures](results/figures/)

Open the submitted notebook in Colab with a GPU runtime and run its cells in order. The report figures can also be regenerated from the exported metrics on a CPU:

```sh
uv run src/plot_analysis.py results/seed42-alpha0p5 --out analysis-figures
```
