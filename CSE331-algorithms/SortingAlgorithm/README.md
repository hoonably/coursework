# Empirical Evaluation of Sorting Algorithms

## Abstract

This project implements thirteen C++ sorting variants from twelve algorithm families and studies how their observed behavior changes with input size, presortedness, numeric type, and stability requirements. Runtime, memory, and correctness-oriented measurements are retained with the source so that the reported comparisons can be inspected independently of the narrative report.

<p align="center">
  <img src="src/results/runtime/compare/random.png" alt="Runtime comparison on random inputs" width="720">
</p>

## Scope

| Family | Implementations |
|---|---|
| Classical | Bubble, Heap, Insertion, Merge, Quick, randomized Quick, Selection |
| Adaptive and advanced | Cocktail Shaker, Comb, Intro, Library, Tim, Tournament |

The benchmark corpus contains arrays of 1,000 to 1,000,000 values in ascending, descending, random, and 50% or 80% partially sorted order. A separate duplicate-key corpus is used for stability testing.

## Method

| Experiment | Protocol | Archived output |
|---|---|---|
| Runtime | Mean of 10 executions per algorithm and input | [`src/results/runtime/`](src/results/runtime/) |
| Memory | Resident-memory sampling before allocation, after allocation, and during sorting | [`src/results/memory/`](src/results/memory/) |
| Stability | Ten repeated trials over `(value, original_index)` records | [`src/results/stability/`](src/results/stability/) |
| Numeric type | `int`, `long long`, `float`, and `double` on the same random input | [`src/results/type/`](src/results/type/) |

The reported accuracy is adjacent-order compliance, `1 - violations / (n - 1)`, expressed as a percentage. Memory measurement uses the macOS Mach API and therefore requires macOS.

## Representative Results

### Runtime on 1,000,000 random integers

| Algorithm | Time (s) | Accuracy |
|---|---:|---:|
| Tim Sort | 0.0407254 | 100.00% |
| Intro Sort | 0.0491607 | 100.00% |
| Quick Sort | 0.0528438 | 100.00% |
| Merge Sort | 0.1078913 | 100.00% |
| Library Sort | 0.1386819 | 99.13% |
| Bubble Sort | 916.6450000 | 100.00% |

Merge, Bubble, Insertion, Cocktail Shaker, Tim, and Tournament Sort preserve duplicate-key order in the archived stability test. Heap, Selection, Quick, Library, Comb, and Intro Sort do not. The memory study records zero additional sorting overhead for the in-place implementations, compared with approximately 947 KB for Merge Sort, 1,454 KB for Tournament Sort, and 2,602 KB for Library Sort.

## Reproduction

The scripts derive all paths from this project directory and can be launched from any working directory:

```bash
python3 src/test_algo/benchmark.py
python3 src/test_memory/benchmark.py
python3 src/test_stability/benchmark.py
python3 src/test_type/benchmark.py
```

Runtime and type summaries can be regenerated after benchmarking:

```bash
python3 src/test_algo/_merge_csv.py
python3 src/test_algo/_make_graph.py
python3 src/test_algo/_compare_graph.py
python3 src/test_type/_merge_csv.py
python3 src/test_type/_generate_pivot_table.py
```

Input corpora may be regenerated with `src/utils/input_generator.py` and `src/utils/stability_input_generator.py`. Full runs include quadratic algorithms and can take many hours at the largest input size.

## Repository and Materials

| Path | Contents |
|---|---|
| [`src/basic_sorting/`](src/basic_sorting/) | Classical implementations |
| [`src/advanced_sorting/`](src/advanced_sorting/) | Adaptive and advanced implementations |
| [`src/test_*/`](src/) | C++ harnesses, benchmark drivers, and result-processing tools |
| [`src/input/`](src/input/) | Runtime and stability input corpora |
| [`src/results/`](src/results/) | CSV measurements and generated PDF/PNG figures |
| [`manual.pdf`](manual.pdf) | Assignment specification |
| [`report.pdf`](report.pdf) | Full project report |

Project page: [Sorting Algorithm](https://jeonghoonpark.com/project/sorting-algorithm)
