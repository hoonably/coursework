# CSE331 · Algorithms

## Abstract

This archive collects two empirical studies completed for CSE331 at UNIST. The work connects classical algorithm design with measured behavior: one study evaluates sorting algorithms across several operational criteria, while the other compares exact and heuristic approaches to the Euclidean traveling salesman problem.

## Scope and Method

| Study | Scope | Evaluation |
|---|---|---|
| [Sorting Algorithms](SortingAlgorithm/) | Thirteen C++ implementations spanning twelve sorting families | Runtime, memory overhead, stability, input order, and numeric type |
| [Traveling Salesman Problem](TravelingSalesman/) | Exact dynamic programming, constructive approximations, flow-based heuristics, and 2-opt | Tour length, approximation ratio, runtime, and scale |

Both projects preserve the original inputs and reported outputs inside their runnable `src/` workspaces. Project-specific assumptions and commands are documented in their respective READMEs.

## Representative Results

The sorting study records Tim Sort as the fastest implementation on the archived one-million-element random input (0.0407254 s), followed by Intro Sort and Quick Sort. In the TSP study, Flow-kNN followed by 2-opt reaches a tour length of 2,696 on `a280`, or approximately 1.045 times the known optimum.

These values describe the archived experimental environment rather than hardware-independent performance guarantees.

## Reproduction

From this directory, launch either project's experiment driver:

```bash
python3 SortingAlgorithm/src/test_algo/benchmark.py
TravelingSalesman/src/run_all_small.sh
```

All Python tools resolve inputs and outputs from their `src/` workspaces, so they may also be invoked from another working directory.

## Repository and Materials

| Path | Material |
|---|---|
| [SortingAlgorithm/](SortingAlgorithm/) | Implementations, benchmark inputs, archived measurements, manual, and report |
| [TravelingSalesman/](TravelingSalesman/) | Solvers, TSPLIB-style datasets, tours, visualizations, summary tables, manual, and report |
| [summary.pdf](summary.pdf) | Course summary |
| [final_solution.pdf](final_solution.pdf) | Final examination solution material |

Project pages: [Sorting Algorithm](https://jeonghoonpark.com/project/sorting-algorithm) · [Traveling Salesman](https://jeonghoonpark.com/project/traveling-salesman)

Lecture material is available through the [course archive](https://naver.me/FpwTxBea).
