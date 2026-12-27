# Assignment 3 · Vaccination Coverage in Asia

## Abstract

This study compares the latest reported vaccination coverage among the fifteen highest-ranking Asian countries. Fully and partially vaccinated populations are normalized by country population, filtered for valid observations, and encoded as a horizontal stacked bar chart.

## Result

<p align="center">
  <img src="figures/result.png" alt="Stacked vaccination-rate chart for Asian countries" width="720">
</p>

## Method

The pipeline removes incomplete records, restricts the sample to Asia, rejects rates above 100 percent, selects the latest observation for each country, and ranks the resulting coverage values. The two stack components distinguish complete from partial vaccination.

## Artifact

| Component | Path |
|---|---|
| Assignment brief | [`manual.pdf`](manual.pdf) |
| Source tree | [`src/`](src/) |
| Entry point | [`src/index.html`](src/index.html) |
| Visualization logic | [`src/js/main.js`](src/js/main.js) |
| Local server | [`src/js/index.js`](src/js/index.js) |
| Package metadata | [`src/package.json`](src/package.json) |
| Reference output | [`figures/reference.png`](figures/reference.png) |

## Reproduction

First acquire the shared dataset as described in [`../src/data/README.md`](../src/data/README.md). Then run from this directory:

```bash
cd src
npm ci
npm start
```

Open [http://localhost:3000](http://localhost:3000).
