# Assignment 2.1 · Drawing Kirby with D3.js

## Abstract

This study reconstructs Kirby through a layered composition of SVG circles and ellipses. A separately authored star rod is loaded with `d3.xml`, transformed as a grouped element, and integrated into the final scene.

## Result

<p align="center">
  <img src="figures/result.png" alt="Kirby composed from SVG primitives" width="360">
</p>

## Artifact

| Component | Path |
|---|---|
| Entry point | [`src/assignment1-1.html`](src/assignment1-1.html) |
| Drawing logic | [`src/index.js`](src/index.js) |
| Imported vector | [`src/starrod.svg`](src/starrod.svg) |
| Stylesheet | [`src/styles.css`](src/styles.css) |
| Reference images | [`figures/reference-1.png`](figures/reference-1.png), [`figures/reference-2.png`](figures/reference-2.png) |

## Reproduction

From this directory, run:

```bash
cd src
python3 -m http.server 8000
```

Then open [http://localhost:8000/assignment1-1.html](http://localhost:8000/assignment1-1.html). A local server is required for the imported SVG request.
