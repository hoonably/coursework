# Assignment 4 · Student Database

A student-score database that combines direct identifier lookup with an ordered index for rank and top-k queries.

## Implementation

| Component | Purpose |
|---|---|
| [`src/student_map.h`](src/student_map.h), [`src/student_map.cpp`](src/student_map.cpp) | Hash-based lookup from student identifiers to scores |
| [`src/student_ordered_map.h`](src/student_ordered_map.h), [`src/student_ordered_map.cpp`](src/student_ordered_map.cpp) | Ordered score index with probabilistic levels |
| [`src/student_database.h`](src/student_database.h), [`src/student_database.cpp`](src/student_database.cpp) | Unified update, removal, ranking, and top-k interface |
| [`src/main.cpp`](src/main.cpp) | Executable test driver |

## Build and Run

```bash
make -C src
./src/build/main
```

Remove generated objects and dependency files with `make -C src clean`.

## Materials

| Resource | Description |
|---|---|
| [Assignment specification](manual.pdf) | Original problem statement and requirements |
