# Shared Data · Our World in Data COVID-19

## Abstract

Several studies use the same country-level COVID-19 observations. The dataset is kept in one course-level directory to preserve a single source of truth and avoid committing a large duplicate into every project.

## Acquisition

From the `CSE468-information-visualization/` directory, run:

```bash
curl -L --create-dirs \
  -o src/data/owid-covid-data.csv \
  https://raw.githubusercontent.com/owid/covid-19-data/f0d53320b19703cf565940d8269181a8423d7032/public/data/owid-covid-data.csv
```

The resulting layout is:

```text
src/data/
├── README.md
└── owid-covid-data.csv
```

## Use

Assignment 3, Midterm Problem 2, the final examination, and the preprocessing practice resolve this file through their local server or repository-relative path. The CSV is intentionally ignored by Git; `.gitkeep` preserves the directory before acquisition.

The upstream dataset is maintained by [Our World in Data](https://ourworldindata.org/coronavirus).
