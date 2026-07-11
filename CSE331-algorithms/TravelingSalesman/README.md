# Exact and Heuristic Methods for the Traveling Salesman Problem

## Abstract

This project compares exact, approximation, local-search, and flow-based methods for Euclidean traveling salesman instances ranging from 20 to 100,000 cities. Each solver emits a TSPLIB-style tour with its measured length and runtime; the repository retains those tours, aggregate tables, and visualizations together with the implementation.

<p align="center">
  <img src="figures/a280/Flow_kNN-a280.png" alt="Flow-kNN tour on a280" width="48%">
  <img src="figures/a280/Flow_kNN(+2opt)-a280.png" alt="Flow-kNN with 2-opt on a280" width="48%">
</p>

## Scope

| Method class | Implementations |
|---|---|
| Exact | Held–Karp dynamic programming for the 20-city instance |
| Constructive | Random tour, greedy nearest neighbor, and preorder traversal of a minimum spanning tree |
| Flow-based | Minimum-cost cycle cover and a k-nearest-neighbor-restricted flow variant |
| Local search | First-improvement 2-opt applied to constructive tours |

The datasets are `weird20`, `a280`, `xql662`, `kz9976`, and `mona_lisa100K`. Known optimum tours are retained where available for direct comparison.

## Method

Small and medium instances use a precomputed distance matrix through `util.h`. The 100,000-city configuration substitutes `util2.h`, computing distances on demand to reduce space from quadratic to linear. Solver-generated `.tour` files record the algorithm, tour length, elapsed time, dimension, and, when applicable, the number of 2-opt iterations; reference optimum tours omit runtime.

The flow methods first construct a minimum-cost assignment, interpret its cycles as subtours, and greedily join those subtours into one Hamiltonian cycle. The kNN variant limits candidate assignment edges before the same merge and local-search stages.

## Representative Results

| Dataset | Reference optimum | Best archived method in scope | Tour length | Ratio |
|---|---:|---|---:|---:|
| `weird20` | 439 | Held–Karp | 439 | 1.0000 |
| `a280` | 2,579 | Flow-kNN + 2-opt | 2,696 | 1.0454 |
| `xql662` | 2,513 | Greedy + 2-opt | 2,693 | 1.0716 |
| `kz9976` | 1,061,882 | Flow + 2-opt | 1,138,579 | 1.0722 |
| `mona_lisa100K` | 5,757,191 | Greedy | 6,846,598 | 1.1892 |

The complete measurements are available in [`src/summary/summary_table.csv`](src/summary/summary_table.csv). Across the medium instances, 2-opt sharply improves even weak initial tours, while its running time grows rapidly with instance size.

<p align="center">
  <img src="figures/mona_lisa100K/Greedy-mona_lisa100K.png" alt="Greedy tour on mona_lisa100K" width="48%">
  <img src="figures/mona_lisa100K/MST-mona_lisa100K.png" alt="MST tour on mona_lisa100K" width="48%">
</p>

## Reproduction

The runners locate the project root themselves and may be invoked from any working directory:

```bash
src/run_all_small.sh
src/run_all_large.sh
```

The small runner compiles the matrix-based solvers and processes their tours. The large runner builds the linear-space Greedy and MST variants for `mona_lisa100K`. Both runners use a temporary build directory and then regenerate the summary and complete rendering set under `src/`; the four figures displayed here are retained separately as curated snapshots. These are full experiments and may run for a substantial amount of time.

To rebuild only the derived materials from existing tours:

```bash
python3 src/_make_summary.py
python3 src/_visualize_tsp_paths.py
```

For an individual matrix-based solver, compile from this project directory so its relative data and output paths resolve correctly:

```bash
clang++ -std=c++17 -O2 src/Greedy.cpp -o /tmp/tsp-greedy -lm
/tmp/tsp-greedy
```

## Repository and Materials

| Path | Contents |
|---|---|
| [`src/`](src/) | C++ solvers, shared headers, runners, and Python post-processing tools |
| [`src/dataset/`](src/dataset/) | TSPLIB-style coordinate instances |
| [`src/tour_paths/`](src/tour_paths/) | Archived solver and optimum tours |
| [`src/tour_image/`](src/tour_image/) | Complete generated PNG rendering set |
| [`src/tour_image_pdf/`](src/tour_image_pdf/) | Generated vector renderings |
| [`src/summary/`](src/summary/) | Aggregate CSV and Markdown tables |
| [`figures/`](figures/) | Selected PNG renderings used in this page |
| [`src/index.html`](src/index.html) | Standalone report viewer |
| [`manual.pdf`](manual.pdf) | Assignment specification |
| [`report.pdf`](report.pdf) | Full project report |

Project page: [Traveling Salesman](https://jeonghoonpark.com/project/traveling-salesman)
