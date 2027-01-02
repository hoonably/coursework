<div align="center">

# GOLD
### Global-Local Synergy for Efficient Visual Grounding in GUI Agents

**Jeonghoon Park** · **Mingyu Kim** · **Hojun Lee** · **Taesik Gong**<br>
UNIST · Undergraduate Thesis · 2026

<a href="https://jeonghoonpark.com/global-local-synergy/"><img src="../../docs/projects/project-page-button.png" width="162" height="42" alt="Project Page"></a>

[Method](#method) · [Results](#results) · [Build](#build-the-thesis) · [Citation](#citation)

</div>

**78% less compute and 0.7 percentage points higher grounding accuracy.** On ScreenSpot-V2, GOLD raised GUI-Actor-3B accuracy from **90.7% to 91.4%** while reducing compute from **70.7 to 15.9 TFLOPs**.

[![ScreenSpot-V2 compute comparison for GUI-Actor-2B and 3B, with grounding accuracy shown above each pair.](highlight.svg)](#results)

## Method

GOLD locates a UI control from a screenshot and a natural-language instruction in three stages.

[![GOLD prunes the full screen, refines local regions at high resolution, then fuses global and local scores.](method.webp)](report.pdf)

1. **Global pruning** identifies candidate regions from attention on a downsampled screenshot.
2. **Local refinement** processes only those regions as high-resolution crops.
3. **Context fusion** combines the full-screen and crop scores to select the final point.

## Results

ScreenSpot-V2 averages from Table 1 of the thesis. GOLD trades some accuracy for lower compute on GUI-Actor-2B and improves both measures on GUI-Actor-3B.

| Model | Grounding accuracy ↑ | Compute (TFLOPs) ↓ |
| --- | ---: | ---: |
| GUI-Actor-2B | 89.3% | 59.2 |
| GUI-Actor-2B + GOLD | 87.5% | **12.0** |
| GUI-Actor-3B | 90.7% | 70.7 |
| GUI-Actor-3B + GOLD | **91.4%** | 15.9 |

The [thesis PDF](report.pdf) also reports Multimodal-Mind2Web results and ablations.

## Build the thesis

[LaTeX source and pdfLaTeX build instructions](../../latex/global-local-synergy/)

## Citation

```bibtex
@misc{park2026gold,
  title  = {Global-Local Synergy for Efficient Visual Grounding in GUI Agents},
  author = {Park, Jeonghoon and Kim, Mingyu and Lee, Hojun and Gong, Taesik},
  year   = {2026},
  url    = {https://jeonghoonpark.com/global-local-synergy/report.pdf}
}
```
