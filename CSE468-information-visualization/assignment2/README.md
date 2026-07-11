# Assignment 2 · Visual Foundations

## Abstract

This assignment isolates two foundations of information visualization: constructing a recognizable figure from SVG primitives and preparing incomplete temporal observations for a line chart. Together, the studies connect declarative drawing with a minimal data-processing pipeline.

## Studies

| Part | Method | Source | Result |
|---|---|---|---|
| [2.1 · SVG composition](part1/) | D3.js geometry and imported SVG | [`part1/src/`](part1/src/) | [Preview](part1/figures/result.png) |
| [2.2 · Temporal processing](part2/) | Missing-value removal, date parsing, and sorting | [`part2/src/`](part2/src/) | [Preview](part2/figures/result.png) |

The original specification is preserved as [`manual.pdf`](manual.pdf).

## Reproduction

From this directory, start a static server:

```bash
python3 -m http.server 8000
```

Open [Part 2.1](http://localhost:8000/part1/src/assignment1-1.html) or [Part 2.2](http://localhost:8000/part2/src/assignment1-2.html).
