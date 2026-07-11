# PIGG

*Personalized Interactive GUI Grounding with Qwen3-VL.*

[Project page](https://jeonghoonpark.com/project/pigg)

## Abstract

PIGG adapts Qwen3-VL-8B-Instruct to user-specific GUI interaction patterns. A global model first learns across users 11–83; personalized models then continue from that checkpoint with three-fold user-level adaptation for users 1–10. This two-stage procedure improves target localization while retaining the general grounding behavior learned from the broader population.

## Results

Evaluation uses the fingertip-20k dataset. Click accuracy measures whether the predicted point lies within 14% of the normalized 1,000-pixel reference width.

| Model | Click accuracy | Mean L2 | Median L2 |
|---|---:|---:|---:|
| Vanilla | 26.03 | 373.39 | 338.25 |
| Global | 34.22 | 322.69 | 290.15 |
| Global + personalized | **44.42** | **260.50** | **185.29** |

## Training Design

- Qwen3-VL-8B-Instruct provides the multimodal base model.
- Global training establishes population-level GUI grounding.
- Personalized training starts from the global checkpoint and uses three-fold cross-validation.
- Evaluation reports click accuracy and Euclidean localization error.

## Setup

```bash
conda create -n pigg python=3.10
conda activate pigg
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install pillow transformers peft accelerate einops natsort qwen-vl-util scikit-learn kagglehub
python src/tools/download.py
python src/tools/fixdir.py
```

The downloaded dataset is stored under `src/dataset/fingertip-20k/` and is not tracked.

## Reproduction

Run experiments from `src/` so the paths in `config.py` resolve consistently.

```bash
cd src
python 1_vanilla_eval.py 0 --u 1 10
python 2_finetune_global.py 0 --lora
python 4_finetune_person.py 0 --lora
```

Checkpoints, logs, evaluation outputs, and visualizations are generated locally and excluded from version control.

## Repository

| Path | Role |
|---|---|
| [`src/config.py`](src/config.py) | Paths, user splits, and hyperparameters |
| [`src/dataset.py`](src/dataset.py) | Training and evaluation datasets |
| [`src/1_vanilla_eval.py`](src/1_vanilla_eval.py) | Zero-shot evaluation |
| [`src/2_finetune_global.py`](src/2_finetune_global.py) | Global adaptation |
| [`src/3_eval_checkpoint.py`](src/3_eval_checkpoint.py) | Checkpoint evaluation |
| [`src/4_finetune_person.py`](src/4_finetune_person.py) | Personalized three-fold adaptation |
| [`src/scripts/`](src/scripts/) | Qwen training and evaluation routines |
| [`src/tools/`](src/tools/) | Dataset acquisition and normalization |
| [`src/specifications/`](src/specifications/) | English and Korean experiment specifications |
| [`src/survey_result.txt`](src/survey_result.txt) | Archived aggregate survey analysis |

## Materials

[Final presentation](final_presentation.pdf) · [Proposal](proposal.pdf) · [Assignment specification](manual.pdf)
