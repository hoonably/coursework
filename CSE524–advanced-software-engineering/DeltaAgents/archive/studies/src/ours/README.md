# MuDelta and CoREBench experiments

- [Archived XGBoost comparison](../../docs/final-evaluation/archived-results.md#xgboost-replay) uses stored test results with static or cached LLM features.
- [Fault APFD and detection-rate replay](../../docs/final-evaluation/archived-results.md#fault-replay) accepts the saved rankings and new XGBoost fits.
- [Dataset construction](dataset_construction/README.md) prepares real CoREBench Coreutils cases, MART mutants, relevance labels, and kill lists.
- [CoreBench files](dataset_construction/corebench) holds the benchmark archives, historical source, and case manifests.
- [LLM augmentation](LLM_EXPERIMENT.md) describes the offline preflight, GPT-6.1 Terra feature extraction, raw API logs, and model training.
- [Evaluation](evaluation/README.md) describes the shared Random and XGBoost comparison.
- [Dependencies](lib/README.md) lists the locally installed LLVM, MART, gnulib, and Python packages.

Run the commands from `src`. The original root-level Python entry points remain available, including `python -B ours/setup_corebench.py` and `python -B ours/llm_pipeline.py --help`.

Use `.env` for the API key. Dataset construction, preflight, and cached training can run offline. Only the explicit `extract` command submits model requests.
