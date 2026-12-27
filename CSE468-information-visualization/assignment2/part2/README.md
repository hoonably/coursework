# Assignment 2.2 · Temporal Data Processing

## Abstract

This study turns an unordered and incomplete temperature series into a valid temporal sequence. Records with missing dates or temperatures are removed, date strings are parsed, and observations are sorted chronologically before the line is rendered.

## Result

<p align="center">
  <img src="figures/result.png" alt="Temperature line chart after data processing" width="720">
</p>

## Artifact

| Component | Path |
|---|---|
| Entry point | [`src/assignment1-2.html`](src/assignment1-2.html) |
| Processing and chart logic | [`src/index.js`](src/index.js) |
| Stylesheet | [`src/styles.css`](src/styles.css) |

## Reproduction

From this directory, run:

```bash
cd src
python3 -m http.server 8000
```

Then open [http://localhost:8000/assignment1-2.html](http://localhost:8000/assignment1-2.html).
