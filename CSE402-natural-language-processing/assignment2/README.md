# Assignment 2 · Sequence-to-Sequence Modeling

*CSE402 · Natural Language Processing*

## Overview

The notebook implements sequence-to-sequence translation models with global attention, global attention without input feeding, and local attention. Archived training arguments are retained for the three experiment variants.

## Repository

| Path | Role |
|---|---|
| [`src/seq2seq.ipynb`](src/seq2seq.ipynb) | Training, evaluation, and analysis notebook |
| [`src/output/`](src/output/) | Archived experiment configurations |
| [`report.pdf`](report.pdf) | Method and result discussion |

## Run

```bash
cd src
jupyter lab seq2seq.ipynb
```

New checkpoints and configurations are written to `src/output/`.
