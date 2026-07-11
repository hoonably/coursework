# Midterm Problem 1 · Multiple-Line Chart Repair

## Abstract

This problem repairs a multiple-line chart of national life expectancy. The corrected implementation parses temporal and quantitative fields, groups observations by country, establishes shared scales, and renders one comparable trajectory per series.

## Result

<p align="center">
  <img src="figures/result.png" alt="Multiple-line chart of life expectancy by country" width="720">
</p>

## Artifact

| Component | Path |
|---|---|
| Source tree | [`src/`](src/) |
| Entry point | [`src/index.html`](src/index.html) |
| Visualization logic | [`src/js/main.js`](src/js/main.js) |
| Local server | [`src/js/index.js`](src/js/index.js) |
| Local dataset | [`src/data/life_expectancy_by_country.csv`](src/data/life_expectancy_by_country.csv) |
| Package metadata | [`src/package.json`](src/package.json) |

## Reproduction

From this directory, run:

```bash
cd src
npm ci
npm start
```

Then open [http://localhost:3000](http://localhost:3000).
