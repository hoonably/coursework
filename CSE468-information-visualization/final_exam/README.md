# Final Examination · Focus and Context

## Abstract

This study combines searchable series selection with a focus-and-context temporal display. A primary line chart presents the selected country in detail, while a secondary brush view controls the visible interval and preserves the broader time span.

## Results

<p align="center">
  <img src="figures/answer-1.png" alt="Searchable country selection and primary line chart" width="720">
</p>

<p align="center">
  <img src="figures/answer-2.png" alt="Brushed focus-and-context line chart" width="720">
</p>

## Artifact

| Component | Path |
|---|---|
| Examination brief | [`manual.pdf`](manual.pdf) |
| Original problem archive | [`src/problem.zip`](src/problem.zip) |
| Initial state | [`src/init.png`](src/init.png) |
| Source tree | [`src/`](src/) |
| Entry point | [`src/index.html`](src/index.html) |
| Visualization modules | [`src/js/`](src/js/) |
| Stylesheet | [`src/styles.css`](src/styles.css) |
| Package metadata | [`src/package.json`](src/package.json) |

## Reproduction

First acquire the shared dataset as described in [`../src/data/README.md`](../src/data/README.md). Then run from this directory:

```bash
cd src
npm ci
npm start
```

Open [http://localhost:3000](http://localhost:3000).
