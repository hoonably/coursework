# Midterm Problem 2 · Multivariate Bubble Chart

## Abstract

This problem constructs a country-level bubble chart from the Our World in Data COVID-19 dataset. Position, radius, and color encode complementary variables while filtering and normalization prepare the observations for comparison.

## Result

<p align="center">
  <img src="figures/result.png" alt="Country-level multivariate bubble chart" width="720">
</p>

## Artifact

| Component | Path |
|---|---|
| Source tree | [`src/`](src/) |
| Entry point | [`src/index.html`](src/index.html) |
| Visualization logic | [`src/js/main.js`](src/js/main.js) |
| Local server | [`src/js/index.js`](src/js/index.js) |
| Package metadata | [`src/package.json`](src/package.json) |

## Reproduction

First acquire the shared dataset as described in [`../../src/data/README.md`](../../src/data/README.md). Then run from this directory:

```bash
cd src
npm ci
npm start
```

Open [http://localhost:3000](http://localhost:3000).
