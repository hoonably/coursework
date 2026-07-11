# ConstraintRAG

*Constraint-aware evidence selection for retrieval-augmented question answering.*

[Project page](https://jeonghoonpark.com/project/constraint-rag)

## Abstract

ConstraintRAG augments sparse retrieval with lightweight question constraints and passage-level diagnostics. BM25 first retrieves candidate passages; the system then measures which question constraints each passage satisfies, reranks the evidence, and prompts an instruction-tuned Llama model for either a concise answer or a coverage-oriented candidate set. The design separates answer quality from evidence recall and makes that trade-off explicit during evaluation.

<p align="center">
  <img src="figures/fig10_main_rag_value_matrix.png" alt="Natural Questions development-set results" width="56%">
  <img src="figures/fig09_selected_vs_rejected_diagnostic_labels.png" alt="Constraint labels in selected and rejected passages" width="40%">
</p>

## Method

1. Retrieve top-ranked passages with BM25 and Pyserini.
2. Decompose each question into answer-relevant constraints.
3. Diagnose retrieved passages against those constraints.
4. Combine retrieval and diagnostic signals to select evidence.
5. Generate a direct answer or a ranked candidate set.

## Results

Results use all 6,515 examples in the Natural Questions development set. Accuracy is normalized subspan exact match.

| Variant | Accuracy | ROUGE-L | Interpretation |
|---|---:|---:|---|
| ConstraintRAG-Direct | 0.3229 | 0.2321 | Primary concise-answer system |
| ConstraintRAG-FirstCandidate | 0.2809 | **0.3205** | Strongest lexical alignment |
| ConstraintRAG-Candidates | 0.3863 | 0.1143 | Broader answer coverage |
| ConstraintRAG-Recall | **0.4562** | 0.0289 | Maximum evidence recall, not concise output |

The full baseline, ablation, and hard-negative analyses are documented in the [report](report.pdf).

## Reproduction

Create a Python 3.12 environment, install the notebook dependencies, and run Jupyter from `src/`.

```bash
conda create -n cse402 python=3.12
conda activate cse402
pip install notebook torch torchvision torchaudio faiss-cpu pyserini wget transformers datasets "accelerate[torch]" evaluate absl-py nltk rouge_score
cd src
jupyter lab main.ipynb
```

Pyserini requires Java. Llama-based experiments also require Hugging Face authentication. The boolean switches near the top of the notebook select training, baseline, ConstraintRAG, ablation, and packaging runs. Caches, checkpoints, logs, generated outputs, and submission archives stay inside `src/` and are intentionally excluded from version control.

## Repository

| Path | Role |
|---|---|
| [`src/main.ipynb`](src/main.ipynb) | End-to-end training and evaluation workflow |
| [`src/constraint_rag.py`](src/constraint_rag.py) | Constraint diagnosis, selection, and answer parsing |
| [`src/proposal_baselines.py`](src/proposal_baselines.py) | Sparse and relevance-only comparison systems |
| [`src/extra_experiments.py`](src/extra_experiments.py) | Metrics, ablations, and hard-negative experiments |
| [`src/model.py`](src/model.py) | Custom Transformer models |
| [`src/model_rag.py`](src/model_rag.py) | Default retrieval-augmented model |
| [`src/dataset/`](src/dataset/) | Pretraining and downstream dataset utilities |
| [`src/utils/`](src/utils/) | Logging, metrics, and retrieval helpers |

## Materials

[Report](report.pdf) · [Proposal](proposal.pdf) · [Assignment specification](manual.pdf)
