# Exercise 2 · Connected Multi-View Dashboard

## Abstract

This exercise studies coordinated interaction across an area chart, a bar chart, and a tabular view. Selections propagate between views, allowing temporal and categorical patterns in chocolate sales to be examined as one connected analytical surface.

## Result

<p align="center">
  <img src="figures/result.png" alt="Connected multi-view chocolate sales dashboard" width="720">
</p>

## Artifact

| Component | Path |
|---|---|
| Source tree | [`src/`](src/) |
| Entry point | [`src/index.html`](src/index.html) |
| Interaction and chart logic | [`src/main.js`](src/main.js) |
| Stylesheet | [`src/style.css`](src/style.css) |
| Local dataset | [`src/chocolate_sales.csv`](src/chocolate_sales.csv) |
| Exercise note | [`next_d3.pdf`](next_d3.pdf) |

## Reproduction

From this directory, run:

```bash
cd src
python3 -m http.server 8000
```

Then open [http://localhost:8000](http://localhost:8000).
