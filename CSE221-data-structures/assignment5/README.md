# Assignment 5 · Shortest Path

A weighted-graph implementation with a min-heap and Dijkstra's algorithm for shortest-distance and route queries.

## Implementation

| Component | Purpose |
|---|---|
| [`src/graph.h`](src/graph.h), [`src/graph.cpp`](src/graph.cpp) | Mutable weighted graph with vertex and edge operations |
| [`src/heap.h`](src/heap.h), [`src/heap.cpp`](src/heap.cpp) | Min-heap used by shortest-path search |
| [`src/dijkstra.h`](src/dijkstra.h), [`src/dijkstra.cpp`](src/dijkstra.cpp) | Shortest-distance and path reconstruction logic |
| [`src/my_vector.h`](src/my_vector.h) | Lightweight vector-like storage used by the graph |
| [`src/main.cpp`](src/main.cpp) | Executable test driver |
| [`src/my_testcase/main.cpp`](src/my_testcase/main.cpp) | Additional test cases retained with the implementation |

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
