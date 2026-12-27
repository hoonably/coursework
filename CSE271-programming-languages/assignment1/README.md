# Assignment 1 · Interpreter

An interpreter for a small functional language with arithmetic, conditionals, lexical binding, procedures, and recursion.

## Implementation

| Component | Purpose |
|---|---|
| [`src/interpreter.scm`](src/interpreter.scm) | Expression evaluation and procedure application |
| [`src/parser.scm`](src/parser.scm), [`src/datatype.scm`](src/datatype.scm) | Concrete-syntax parsing and abstract data types |
| [`src/environments.scm`](src/environments.scm) | Lexical environment representation |
| [`src/run-tests.scm`](src/run-tests.scm), [`src/test-infra.scm`](src/test-infra.scm) | Executable test suite and test support |
| [`src/utils.scm`](src/utils.scm) | Shared debugging utility |

## Build and Run

Install [Racket](https://racket-lang.org/download/), then run the suite from this directory:

```bash
racket src/run-tests.scm
```

## Materials

| Resource | Description |
|---|---|
| [Assignment specification](manual.md) | Language grammar, semantics, and required tasks |
| [Visual Studio Code](https://code.visualstudio.com/download) | Optional editor for the Racket sources |
