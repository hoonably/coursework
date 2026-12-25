<div align="center">

# FLED
### Counterfactual Replay for Client Removal in Federated Speculative Decoding

**Jeonghoon Park**<br>
Ulsan National Institute of Science and Technology (UNIST) · AI515 · 2026

<a href="https://jeonghoonpark.com/fled/"><img src="../../docs/projects/project-page-button.png" width="176" height="42" alt="Project Page"></a>

[PDF](docs/report.pdf) · [Method](#method) · [Results](#results) · [Reproduce](#reproduce-the-results) · [Citation](#citation)

</div>

**FLED-Replay used 67.4% less storage than full replay on PolicyQA.** Under Live selection, both archives recovered all 2,800 heads under fixed prefix predictions. FLED-Replay used 4.373 MB of storage, compared with 13.398 MB for full replay.

[![Two heatmaps compare verifier-call disagreement by collector and fitter on S256. A line plot shows disagreement rising with FedAvg training rounds on PolicyQA.](docs/figures/stale-live-records.webp)](docs/report.pdf#page=7)

*Figure 2. The heatmaps separate the collector from the fitting algorithm on S256. The line plot shows how disagreement grows as FedAvg fits stale records for more rounds on PolicyQA.*

## Method

Client updates can change which tokens other participants propose and which errors they record. FLED studies how to remove a client when its updates have already influenced those records.

[![Three panels showing guaranteed proposal positions and how FLED-Design and FLED-Replay recover survivor updates under Frozen and Live sampling.](docs/figures/removal-routes.webp)](docs/report.pdf#page=2)

*Figure 1. FLED-Design preserves survivor records by restricting collection to guaranteed proposal positions and freezing sample selection. FLED-Replay archives enough candidates to reconstruct samples when selection follows the current draft’s errors.*

## Results

Exact head counts pool five updates and 560 PolicyQA departures per update under fixed prefix predictions. Storage is measured separately for iterative methods and Fed3R.

| Selection | Removal strategy | Exact heads ↑ | Iterative storage (MB) ↓ | Fed3R storage (MB) ↓ |
| --- | --- | ---: | ---: | ---: |
| Frozen | Observed + fixed log | 0/2,800 | 3.353 | 1.118 |
| Frozen | **FLED-Design** | **2,800/2,800** | 3.353 | 1.118 |
| Live | Fixed log | 0/2,800 | 3.353 | 1.118 |
| Live | Full replay | 2,800/2,800 | 13.398 | 13.398 |
| Live | Quota replay | 2,800/2,800 | 6.701 | 6.701 |
| Live | **FLED-Replay** | **2,800/2,800** | 4.373 | 4.373 |

[Report, Table 2](docs/report.pdf#page=5) · [Saved results](results/)

## Reproduce the results

Run the following commands from this directory on Linux x86-64. The self-test checks the proposal and replay rules on short token sequences. The table generator reads the saved metrics and writes LaTeX rows to the specified output directory. Both run on CPU.

```sh
uv run --project src python src/FLED.py selftest
uv run --project src python src/analysis/rebuild_tables.py generated-tables
```

The first PolicyQA reproduction uses the Qwen3 0.6B draft and 4B verifier. The reference setup used four NVIDIA H200 GPUs. Each worker loads its own draft and verifier. Use `--world 1` for serial trace collection on a GPU with sufficient VRAM.

```sh
uv run --project src --extra gpu python src/FLED.py reproduce --root runs/policy --world 4
uv run --project src python src/FLED.py design --policy-only --policy runs/policy --out runs/comparison
```

Run `uv run --project src python src/FLED.py --workflow` for the larger experiment suite and the hardware requirements. Use `--extra figures` with uv for the Matplotlib figure commands.

[Assignment brief](docs/assignment.pdf) · [Table generator](src/analysis/rebuild_tables.py)

## Citation

```bibtex
@techreport{park2026fled,
  title        = {{FLED}: Counterfactual Replay for Client Removal in Federated Speculative Decoding},
  author       = {Park, Jeonghoon},
  institution  = {Ulsan National Institute of Science and Technology},
  year         = {2026},
  url          = {https://jeonghoonpark.com/fled/assets/report.pdf}
}
```
