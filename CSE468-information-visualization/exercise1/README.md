# Exercise 1 · Chocolate Sales Dashboard

## Abstract

This exercise develops an interactive view of chocolate sales across categorical dimensions. The chart combines quantitative comparison with category filters so the displayed subset can be inspected without leaving the primary view.

## Result

<p align="center">
  <img src="figures/result.png" alt="Interactive chocolate sales dashboard" width="720">
</p>

## Artifact

| Component | Path |
|---|---|
| Source tree | [`src/`](src/) |
| Entry point | [`src/index.html`](src/index.html) |
| Visualization logic | [`src/script.js`](src/script.js) |
| Stylesheet | [`src/style.css`](src/style.css) |
| Local dataset | [`src/chocolate_sales.csv`](src/chocolate_sales.csv) |
| Exercise brief | [`kaggle_data_visualization_exercise.pdf`](kaggle_data_visualization_exercise.pdf) |
| Prompting note | [`structured_prompting_for_data_visualization.pdf`](structured_prompting_for_data_visualization.pdf) |
| Prompt record | [`src/prompt.txt`](src/prompt.txt) |

## Reproduction

From this directory, run:

```bash
cd src
python3 -m http.server 8000
```

Then open [http://localhost:8000](http://localhost:8000).
