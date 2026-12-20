<div align="center">

# The Traveling Salesman Problem
### From Exact 20-City Tours to 100,000-City Heuristics

**Jeonghoon Park**<br>
UNIST · CSE331

<a href="https://jeonghoonpark.com/traveling-salesman/"><img src="../../docs/projects/project-page-button.png" width="176" height="42" alt="Project Page"></a>

[Method](#method) · [Results](#results) · [Reproduce](#reproduce-the-results) · [Citation](#citation)

</div>

**What does a tour through 100,000 cities look like?** On the Mona Lisa instance, the nearest-neighbor tour traces the portrait using distances computed on demand. On the smaller 280-city instance, 2-opt shortened the Flow-kNN tour from **3,348 to 2,696 (19.5%)**, finishing **4.5% above the known optimum**.

<p align="center">
  <img src="docs/figures/mona_lisa100K/Greedy-mona_lisa100K.png" alt="Greedy tour on mona_lisa100K" width="48%">
  <img src="docs/figures/mona_lisa100K/MST-mona_lisa100K.png" alt="MST tour on mona_lisa100K" width="48%">
</p>

*Mona Lisa, 100,000 cities. Greedy nearest neighbor (left) and minimum-spanning-tree traversal (right) produce two different tours through the same points.*

## Method

![Flow-kNN restricts candidate edges, solves a minimum-cost assignment, merges the resulting cycles and then applies 2-opt.](docs/figures/method-overview.png)

*The schematic traces the Flow-kNN route from candidate edges to local search. The a280 figures below show the archived before-and-after tours.*

1. **Build candidate edges.** In Flow-kNN, restrict candidate assignment edges to each city’s nearest neighbors.
2. **Solve and merge.** Solve a minimum-cost assignment, interpret its cycles as subtours, and greedily join them into one Hamiltonian cycle.
3. **Refine the tour.** Run first-improvement 2-opt to shorten the cycle.

We compare these solvers against constructive heuristics and reference optima where available. The matrix-based solver precomputes distances on small and medium instances. The 100,000-city configuration computes distances on demand to keep memory linear in the number of cities.

<p align="center">
  <img src="docs/figures/a280/Flow_kNN-a280.png" alt="Flow-kNN tour before local search on a280" width="48%">
  <img src="docs/figures/a280/Flow_kNN(+2opt)-a280.png" alt="Flow-kNN tour after 2-opt local search on a280" width="48%">
</p>

*a280 before and after 2-opt. The refinement removes crossings and shortens the tour by 652 distance units.*

## Results

| Dataset | Reference optimum | Best archived method in scope | Tour length | Ratio |
|---|---:|---|---:|---:|
| `weird20` | 439 | Held–Karp | 439 | 1.0000 |
| `a280` | 2,579 | Flow-kNN + 2-opt | 2,696 | 1.0454 |
| `xql662` | 2,513 | Greedy + 2-opt | 2,693 | 1.0716 |
| `kz9976` | 1,061,882 | Flow + 2-opt | 1,138,579 | 1.0722 |
| `mona_lisa100K` | 5,757,191 | Greedy | 6,846,598 | 1.1892 |

The complete measurements are available in [`src/summary/summary_table.csv`](results/summary/summary_table.csv). Across the medium instances, 2-opt sharply improves even weak initial tours, while its running time grows rapidly with instance size.

## Reproduce the results

Run the matrix-based suite and the linear-memory Greedy/MST comparisons from the project directory. Both runners write tours, summaries, and renderings to `results/`.

```bash
bash src/run_all_small.sh
bash src/run_all_large.sh
```

To rebuild the tables and figures from archived tours without rerunning the solvers, use:

```bash
python3 src/_make_summary.py
python3 src/_visualize_tsp_paths.py
```

| Goal | Entry point |
| --- | --- |
| Compare tours with reference optima | [Coordinates](data/) · [Archived tours](results/tour_paths/) · [Summary CSV](results/summary/summary_table.csv) |
| Browse the experiment figures | [Report viewer](docs/demo/index.html) · [Vector exports](results/tour_image_pdf/) |

## Citation

```bibtex
@techreport{park2025tsp,
  title        = {Exact and Heuristic Methods for the Traveling Salesman Problem},
  author       = {Park, Jeonghoon},
  institution  = {Ulsan National Institute of Science and Technology},
  year         = {2025},
  note         = {CSE331 Assignment 2},
  url          = {https://github.com/hoonably/coursework/blob/main/CSE331-algorithms/TravelingSalesman/docs/report.pdf}
}
```
