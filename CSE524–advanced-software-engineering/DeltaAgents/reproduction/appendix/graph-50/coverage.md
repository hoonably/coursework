# Graph input coverage on the 50-commit cohort

The source-only audit checks all 4,007 paired mutants (8,014 revision-level inputs). A mapped site means that the compiler assigned at least one graph node to the mutant's exact file and line. A path may begin at the edit or at the mutant. All edges then follow their declared direction.

| Project | Commits | Paired candidates | Site mapped on both revisions | Path on either revision |
|---|---:|---:|---:|---:|
| Coreutils | 18 | 2,765 | 2,667 | 1,615 |
| Commons CSV | 16 | 699 | 699 | 346 |
| Commons CLI | 16 | 543 | 501 | 312 |
| All | 50 | 4,007 | 3,867 | 2,273 |

## What the models could see

The six status columns partition each revision. Cross-function counts describe a subset of the paths. “No mapped edit” includes revisions with zero added or zero removed lines. The 12-edge bound and the call/return restriction can leave genuine relations outside the search.

| Project | Revision | Same compiled node | Dependency or call | Control flow | No path ≤12 | No mapped edit | Unmapped site | Cross-function paths |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Coreutils | pre | 3 | 1,078 | 8 | 946 | 632 | 98 | 702 |
| Coreutils | post | 3 | 1,591 | 20 | 1,053 | 0 | 98 | 1,085 |
| Commons CSV | pre | 0 | 251 | 36 | 385 | 27 | 0 | 243 |
| Commons CSV | post | 0 | 294 | 35 | 370 | 0 | 0 | 284 |
| Commons CLI | pre | 0 | 254 | 52 | 194 | 1 | 42 | 270 |
| Commons CLI | post | 0 | 252 | 55 | 194 | 0 | 42 | 265 |
| All | pre | 3 | 1,583 | 96 | 1,525 | 660 | 140 | 1,215 |
| All | post | 3 | 2,137 | 110 | 1,617 | 0 | 140 | 1,634 |

The auditor rebuilt the archived production diffs from Git blobs, checked both operator byte offsets, source coordinates and substitutions against the frozen cards, and matched every source-located graph node to its revision. It recomputed shortest reachability independently for all statuses. For each displayed path it checked the two anchored endpoints, every typed edge, direction, length, call/return ordering, and displayed source text against the public model input. It uses only the archived plans within the observations bundle and the signed source cards. The output measures input coverage.

## Reproduce Cli-38

For candidate `a06706d227c99d27` on the child revision, the changed return in `DefaultParser.java` reaches the mutant in `handleUnknownToken` through 7 edges. This is a possible static relation within the original program.

| Line | Method | Source | Edge to next |
|---:|---|---|---|
| 312 | `isShortOption` | `return true;` | result |
| 291 | `isOption` | `return isLongOption(token) \|\| isShortOption(token);` | result |
| 263 | `isArgument` | `return !isOption(token) \|\| isNegativeNumber(token);` | result |
| 233 | `handleToken` | `else if (currentOption != null && currentOption.acceptsArg() && isArgument(token))` | control |
| 237 | `handleToken` | `else if (token.startsWith("--"))` | control |
| 241 | `handleToken` | `else if (token.startsWith("-") && !"-".equals(token))` | control |
| 247 | `handleToken` | `handleUnknownToken(token);` | argument |
| 358 | `handleUnknownToken` | `if (token.startsWith("-") && token.length() > 1 && !stopAtNonOption)` | — |

## Reproduce without a compiler

From the repository root, run `python3 src/ours/graph_context/graph_audit.py verify`. An independent run reproduced all 8,014 statuses from an empty source cache with only Git on the Python process PATH. The command opens the committed full-graph archive directly, materializes the pinned source repos if needed and compares the audit with `coverage.json`. The signed model-visible evidence is in `graph-evidence.json.gz`. Exact instruction-node witnesses are regenerated from the full graphs. Each revision has compressed and canonical SHA-256 digests in the archive manifest.

Full-graph archive SHA-256 is `29a02a2210b2fcd91cfe8f7b32ddeedae54282ec8eaab107192c28de96238fcb`. The digest over independently rebuilt canonical graphs is `70a848de31f6b84454f4ab05712cf15ab19f474709184ff65402a80b08d667c7`.

## Compiler cost

A separate CPU-only rebuild used 4 workers per stage. Coreutils produced 36 graphs in 6.653 s. Commons CLI and CSV produced 64 graphs in 17.313 s. Stage times include export, subject compilation, graph extraction and writing. The pinned source repos, preconfigured C build image and Java helper were warm. All 100 parsed graphs equaled their frozen counterparts. For a compiler-equipped checkout, materialize the source repos and plans with `python3 datasets/setup_50.py`, prepare the extractor prerequisites, then run `python3 src/ours/graph_context/graph_audit.py rebuild --workers 4`.
