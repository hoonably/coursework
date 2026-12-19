<div align="center">

# PIGG
### Personalized Interactive GUI Grounding with Qwen3-VL

**Jeonghoon Park** · **Seungmin Cho**<br>
UNIST · CSE403

[![Slides (Google Slides)](https://img.shields.io/badge/Slides-Online-385C85?style=flat-square)](https://docs.google.com/presentation/d/e/2PACX-1vQYBVi2tksulYIl3md-KFr21JECV8q4AXN1Gm8CWcmTEWtq4eKTPJDPCu4Zpybsrg/pub?start=false)

[Method](#method) · [Results](#results) · [Reproduce](#reproduce-the-results) · [Citation](#citation)

</div>

**Where would this user tap?** PIGG first adapts Qwen3-VL across users, then uses LoRA to specialize it for each target user. On fingertip-20k, click accuracy rose from **26.03%** out of the box to **34.22%** with global training and **44.42%** after personalization.

[![Two GUI grounding examples showing the predicted tap, the reference tap, and the tolerance region.](docs/figures/qualitative-examples.png)](docs/slides.pdf#page=19)

*Qualitative examples from the presentation. The left prediction lands inside the tolerance region. The right one misses the target in a denser interface.*

## Method

- Qwen3-VL-8B-Instruct provides the multimodal base model.
- Global training adapts the model on users 11–83.
- Per-user LoRA starts from the global checkpoint and uses three-fold cross-validation on users 1–10.
- Evaluation reports click accuracy and Euclidean localization error.

![PIGG training pipeline. Qwen3-VL-8B-Instruct is fine-tuned on users 11–83 to create a global checkpoint. The checkpoint initializes rank-8 LoRA for each of users 1–10, evaluated with three-fold cross-validation.](docs/figures/training-pipeline.png)

*Stage one learns a shared model from users 11–83. Stage two starts from that checkpoint and trains a rank-8 LoRA adapter for each target user.*

## Results

Evaluation uses the fingertip-20k dataset. Click accuracy measures whether the predicted point lies within 14% of the normalized 1,000-pixel reference width.

| Model | Click accuracy (%) | Mean L2 | Median L2 |
|---|---:|---:|---:|
| Vanilla | 26.03 | 373.39 | 338.25 |
| Global | 34.22 | 322.69 | 290.15 |
| Global + personalized | **44.42** | **260.50** | **185.29** |

## Reproduce the results

Prepare the dataset and dependencies from the project directory. The training commands use GPU 0 and a CUDA-enabled PyTorch build.

```bash
conda create -n pigg python=3.10
conda activate pigg
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
python -m pip install pillow transformers peft accelerate einops natsort qwen-vl-util scikit-learn kagglehub
python src/tools/download.py
python src/tools/fixdir.py
```

Run the vanilla evaluation, train the full global checkpoint, then run the per-user LoRA folds from `src/`.

```bash
cd src
python 1_vanilla_eval.py 0 --u 1 10
python 2_finetune_global.py 0
python 4_finetune_person.py 0 --lora
```

| Goal | Entry point |
| --- | --- |
| Evaluate the global checkpoint on target users | Run `python 3_eval_checkpoint.py 0 --checkpoint /path/to/global-checkpoint`. [Evaluation script](src/3_eval_checkpoint.py) |
| Inspect user splits and hyperparameters | [Configuration](src/config.py) · [Experiment specification](docs/specifications/) |
| Follow both stages of adaptation | [Global training](src/2_finetune_global.py) · [Per-user folds](src/4_finetune_person.py) |

## Citation

```bibtex
@misc{parkcho2025pigg,
  title        = {{PIGG}: Personalized Interactive GUI Grounding},
  author       = {Park, Jeonghoon and Cho, Seungmin},
  howpublished = {Ulsan National Institute of Science and Technology CSE403 course project presentation},
  year         = {2025},
  url          = {https://github.com/hoonably/coursework/blob/main/CSE403-deep-learning/PIGG/docs/slides.pdf}
}
```
