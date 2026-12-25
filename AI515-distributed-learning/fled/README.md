# FLED · Counterfactual Replay for Client Removal in Federated Speculative Decoding

In federated speculative decoding, one client's updates can change the training examples other clients collect. FLED studies when surviving clients' statistics can be reused and when the training trajectory must be replayed. In the reported PolicyQA setting, replay restored the training trajectory using 67.4% less storage than the full replay archive.

- [Report](docs/report.pdf) · [Assignment brief](docs/assignment.pdf)
- [Research implementation](src/FLED.py) · [Table generator](src/analysis/rebuild_tables.py) · [Saved results](results/)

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
