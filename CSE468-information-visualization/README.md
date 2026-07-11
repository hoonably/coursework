# CSE468 · Information Visualization

## Abstract

This archive collects a sequence of studies in visual representation, data transformation, and interaction design. The work progresses from SVG primitives and D3.js data binding to coordinated views, stacked encodings, and focus-and-context exploration.

## Collection

| Study | Focus | Record |
|---|---|---|
| [Assignment 2](assignment2/) | SVG composition and JavaScript data processing | Two-part assignment |
| [Assignment 3](assignment3/) | Ranked vaccination coverage in Asia | Stacked bar chart |
| [Exercise 1](exercise1/) | Categorical filtering and sales comparison | Interactive dashboard |
| [Exercise 2](exercise2/) | Selection across linked views | Coordinated dashboard |
| [Midterm](midterm/) | Chart repair and multivariate encoding | Two visualization problems |
| [Final examination](final_exam/) | Search, brushing, and temporal context | Interactive line chart |
| [Practice studies](practice/) | Core D3.js techniques | Eight focused examples |

## Repository Convention

Each study keeps only its README, final documents, and curated figures at the study root. The complete runnable project—including HTML, JavaScript, styles, package metadata, local data, prompts, and original starter artifacts—lives under `src/`.

## Shared Data

Large source data is stored once under [`src/data/`](src/data/). Studies that use the Our World in Data COVID-19 dataset expect `src/data/owid-covid-data.csv`; acquisition and provenance are documented in the [data record](src/data/README.md).

## Reproduction

Static studies can be served from this directory:

```bash
python3 -m http.server 8000
```

Node-based studies are installed and launched from their `src/` directories. See each study README for its entry point and data requirements.

Course material is available through the [lecture archive](https://naver.me/5t7SJdPc).
