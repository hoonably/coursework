# Assignment 3 · Static Types

Parallel implementations of a type checker for annotated programs and a type inferrer for unannotated programs.

## Implementation

| System | Purpose | Source |
|---|---|---|
| Type checking | Validates expressions against explicit type annotations | [`src/type-checking/`](src/type-checking/) |
| Type inference | Derives expression types through constraints and unification | [`src/type-inference/`](src/type-inference/) |

Each directory contains its own parser, type environment, data definitions, implementation, and test suite.

## Build and Run

Install [Racket](https://racket-lang.org/download/), then run both suites from this directory:

```bash
racket src/type-checking/run-tests.scm
racket src/type-inference/run-tests.scm
```

## Materials

| Resource | Description |
|---|---|
| [Assignment specification](manual.md) | Typed language grammar and required checking and inference tasks |
| [Visual Studio Code](https://code.visualstudio.com/download) | Optional editor for the Racket sources |
