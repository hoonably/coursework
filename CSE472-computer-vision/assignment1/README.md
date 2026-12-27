# Assignment 1 · Visual Recognition

*CSE472 · Computer Vision*

## Overview

The assignment compares two recognition pipelines. The first uses a Bag-of-Visual-Words representation with classical classifiers; the second trains a convolutional model to read hour and minute values from synthetic clock images. Source, archived figures, and the final report are retained together.

## Setup

```bash
conda create -n cv python=3.10
conda activate cv
pip install opencv-python numpy matplotlib tqdm
pip install torch torchvision
```

For CUDA-specific PyTorch wheels, replace the final command with the appropriate index URL for the local CUDA version.

## Run

Run each experiment from its own source directory so its dataset and result paths remain local.

```bash
cd src/BOW
tar -xzf dataset.tar.gz
python BOW.py
```

```bash
cd src/CNN
python CNN.py
```

## Repository

| Path | Role |
|---|---|
| [`src/BOW/BOW.py`](src/BOW/BOW.py) | Bag-of-Visual-Words experiment |
| [`src/BOW/results/`](src/BOW/results/) | Classification tables and figures |
| [`src/CNN/CNN.py`](src/CNN/CNN.py) | Synthetic clock generation, training, and evaluation |
| [`src/CNN/results/`](src/CNN/results/) | Loss and error analysis figures |

## Materials

[Report](report.pdf) · [Assignment specification](manual.pdf)
