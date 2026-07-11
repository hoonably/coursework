# Assignment 2 · Parameter Passing and References

Four interpreter variants that expose how stores and evaluation strategy change the behavior of mutation and procedure calls.

## Implementation

| Variant | Semantics | Source |
|---|---|---|
| Explicit reference | Programs allocate, dereference, and update locations directly | [`src/explicit-ref/`](src/explicit-ref/) |
| Call by value | Procedures receive evaluated values | [`src/call-by-val/`](src/call-by-val/) |
| Call by reference | Procedures can receive caller locations | [`src/call-by-ref/`](src/call-by-ref/) |
| Call by name | Arguments are evaluated on demand | [`src/call-by-name/`](src/call-by-name/) |

## Build and Run

Install [Racket](https://racket-lang.org/download/), then run each suite from this directory:

```bash
racket src/explicit-ref/run-tests.scm
racket src/call-by-val/run-tests.scm
racket src/call-by-ref/run-tests.scm
racket src/call-by-name/run-tests.scm
```

## Materials

| Resource | Description |
|---|---|
| [Assignment specification](manual.md) | Reference semantics, language grammar, and required tasks |
| [Visual Studio Code](https://code.visualstudio.com/download) | Optional editor for the Racket sources |
