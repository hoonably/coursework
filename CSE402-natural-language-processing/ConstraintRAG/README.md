<div align="center">

# ConstraintRAG
### Diagnosing Hard Negatives in Retrieval-Augmented Question Answering

**Jeonghoon Park**<br>
UNIST · CSE402

[![Report (PDF)](https://img.shields.io/badge/Report-PDF-285E59?style=flat-square)](docs/report.pdf) [![Slides (Google Slides)](https://img.shields.io/badge/Slides-Online-385C85?style=flat-square)](https://docs.google.com/presentation/d/e/2PACX-1vSLSFQ0fReS9BSODJQUtbjxCkEi10rgTAPbJH8y66i7zBusm-1w7GsCDnio2UHMPg/pub?start=false)

[Method](#method) · [Results](#results) · [Reproduce](#reproduce-the-results) · [Citation](#citation)

</div>

**A passage can look relevant and still miss what the question asks for.** ConstraintRAG checks retrieved passages against question-specific constraints before generating an answer. On **6,515 Natural Questions examples**, the concise variant scored **32.29%** on normalized subspan exact match, close to the relevance-only baseline (**32.25%**). Returning candidate sets reached **38.63%** answer coverage with lower ROUGE-L.

![Natural Questions development results for single-answer RAG variants, comparing accuracy and ROUGE.](docs/figures/fig10_main_rag_value_matrix.png)

*Single-answer evaluation. ConstraintRAG-Direct stays close to relevance-only retrieval on accuracy and improves ROUGE-L. Candidate-set coverage is reported separately below.*

## Method

[![ConstraintRAG Figure 1. BM25 retrieval, question decomposition, passage-level constraint diagnostics, constraint-aware selection, and four output variants.](docs/figures/constraint-rag-pipeline.png)](docs/report.pdf#page=3)

*Figure 1 from the report. For the question about “Twinkle, Twinkle, Little Star,” the diagnostic selector keeps evidence for the correct relation while flagging plausible passages that miss or contradict it.*

1. Retrieve top-ranked passages with BM25 and Pyserini.
2. Decompose each question into answer-relevant constraints.
3. Diagnose retrieved passages against those constraints.
4. Keep the top BM25 passage as a recall anchor and use the diagnostic signals to select the remaining evidence.
5. Generate a direct answer or a ranked candidate set.

## Results

Results use all 6,515 examples in the Natural Questions development set. Accuracy is normalized subspan exact match.

| Variant | Accuracy | ROUGE-L | Interpretation |
|---|---:|---:|---|
| RelevanceOnlyRAG | 0.3225 | 0.2179 | Relevance-only baseline |
| ConstraintRAG-Direct | 0.3229 | 0.2321 | Primary concise-answer system |
| ConstraintRAG-FirstCandidate | 0.2809 | **0.3205** | Strongest lexical alignment |
| ConstraintRAG-Candidates | 0.3863 | 0.1143 | Multi-answer candidate set |
| ConstraintRAG-Recall | **0.4562** | 0.0289 | Broadest candidate set |

The full baseline, ablation, and hard-negative analyses are documented in the [report](docs/report.pdf).

![Diagnostic-label shares for selected and rejected passages.](docs/figures/fig09_selected_vs_rejected_diagnostic_labels.png)

## Reproduce the results

Use Python 3.12 and a Java installation for Pyserini. The Llama-based runs require access to the model on Hugging Face.

```bash
conda create -n cse402 python=3.12
conda activate cse402
python -m pip install notebook torch torchvision torchaudio faiss-cpu pyserini wget transformers datasets "accelerate[torch]" evaluate absl-py nltk rouge_score
cd src
jupyter lab main.ipynb
```

Select the training, baseline, ConstraintRAG, or ablation run in the notebook’s configuration cell. Downloaded inputs are cached in `data/`, and logs, checkpoints, and evaluation outputs are written to `results/`.

| Goal | Entry point |
| --- | --- |
| Follow retrieval and evidence selection | [Notebook](src/main.ipynb) · [Constraint diagnostics](src/constraint_rag.py) |
| Trace the baseline and ablation experiments | [Baselines](src/proposal_baselines.py) · [Metrics and experiments](src/extra_experiments.py) |
| Read the original project design | [Proposal](docs/proposal.pdf) |

## Citation

```bibtex
@techreport{park2026constraintrag,
  title        = {{ConstraintRAG}: Constraint-Violation Diagnostics for Hard-Negative Filtering in {NQ RAG}},
  author       = {Park, Jeonghoon},
  institution  = {Ulsan National Institute of Science and Technology},
  year         = {2026},
  url          = {https://github.com/hoonably/coursework/blob/main/CSE402-natural-language-processing/ConstraintRAG/docs/report.pdf}
}
```
