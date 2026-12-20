<div align="center">

# Empirical Evaluation of Sorting Algorithms
### Runtime, Stability, and Memory Across 13 C++ Implementations

**Jeonghoon Park**<br>
UNIST · CSE331

<a href="https://jeonghoonpark.com/sorting-algorithm/"><img src="../../docs/projects/project-page-button.png" width="176" height="42" alt="Project Page"></a>

[Method](#method) · [Results](#results) · [Reproduce](#reproduce-the-results) · [Citation](#citation)

</div>

**How much does the input matter when choosing a sorting algorithm?** On one million random integers, Tim Sort completed in **40.7 ms**, Intro Sort in **49.2 ms**, and Merge Sort in **107.9 ms**. The study repeats the comparison across five input orders and separately measures memory use and whether equal keys retain their order.

![Runtime curves for the compared sorting algorithms at increasing random input sizes.](docs/figures/random.png)

*Random integers from 1,000 to 1,000,000 elements. Each point is the mean of 10 executions for that algorithm and input.*

## Method

We benchmark 13 C++ implementations on arrays from 1,000 to 1,000,000 values in ascending, descending, random, and 50% or 80% partially sorted order.

- **Runtime.** Average 10 runs per algorithm and input. [Measurements](results/runtime/)
- **Memory.** Sample resident memory before allocation, after allocation, and during sorting, using the macOS Mach API. [Measurements](results/memory/)
- **Stability.** Track each duplicate key’s original index across 10 trials. [Measurements](results/stability/)
- **Numeric type.** Run the same random input as integers, long integers, floats, and doubles. [Measurements](results/type/)

The table’s accuracy column is the percentage of adjacent pairs in sorted order.

## Results

Each entry below uses one million random integers.

| Algorithm | Time (s) | Accuracy |
|---|---:|---:|
| Tim Sort | 0.0407254 | 100.00% |
| Intro Sort | 0.0491607 | 100.00% |
| Quick Sort | 0.0528438 | 100.00% |
| Merge Sort | 0.1078913 | 100.00% |
| Library Sort | 0.1386819 | 99.13% |
| Bubble Sort | 916.6450000 | 100.00% |

Merge, Bubble, Insertion, Cocktail Shaker, Tim, and Tournament Sort preserve duplicate-key order in the archived stability test. Heap, Selection, Quick, Library, Comb, and Intro Sort do not. The memory study records zero additional sorting overhead for the in-place implementations, compared with approximately 947 KB for Merge Sort, 1,454 KB for Tournament Sort, and 2,602 KB for Library Sort.

## Reproduce the results

Use a C++ compiler and Python 3. The resident-memory benchmark requires macOS. Full runs with quadratic algorithms can take hours at the largest input size.

```bash
python3 src/benchmarks/runtime/benchmark.py
python3 src/benchmarks/memory/benchmark.py
python3 src/benchmarks/stability/benchmark.py
python3 src/benchmarks/numeric-types/benchmark.py
```

Regenerate the tables and plots from benchmark outputs.

```bash
python3 src/benchmarks/runtime/_merge_csv.py
python3 src/benchmarks/runtime/_make_graph.py
python3 src/benchmarks/runtime/_compare_graph.py
python3 src/benchmarks/numeric-types/_merge_csv.py
python3 src/benchmarks/numeric-types/_generate_pivot_table.py
```

| Goal | Entry point |
| --- | --- |
| Read the sorting implementations | [Classical](src/basic_sorting/) · [Adaptive and advanced](src/advanced_sorting/) |
| Regenerate test inputs | [Runtime corpus](src/utils/input_generator.py) · [Stability corpus](src/utils/stability_input_generator.py) |
| Inspect archived measurements | [Results and figures](results/) |

## Citation

```bibtex
@techreport{park2025sorting,
  title        = {Empirical Evaluation of Sorting Algorithms},
  author       = {Park, Jeonghoon},
  institution  = {Ulsan National Institute of Science and Technology},
  year         = {2025},
  note         = {CSE331 Assignment 1},
  url          = {https://github.com/hoonably/coursework/blob/main/CSE331-algorithms/SortingAlgorithm/docs/report.pdf}
}
```
