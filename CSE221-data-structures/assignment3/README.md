# Assignment 3 · Linear Containers

A C++ implementation of a doubly linked list, a bounded stack, and a deque with explicit overflow and empty-container errors.

## Implementation

| Component | Purpose |
|---|---|
| [`src/doubly_linked_list.h`](src/doubly_linked_list.h), [`src/doubly_linked_list.cpp`](src/doubly_linked_list.cpp) | Node-based bidirectional list |
| [`src/stack.h`](src/stack.h), [`src/stack.cpp`](src/stack.cpp) | Bounded last-in, first-out container |
| [`src/deque.h`](src/deque.h), [`src/deque.cpp`](src/deque.cpp) | Double-ended queue built on the list abstraction |
| [`src/container_exception.h`](src/container_exception.h) | Shared container error types |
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
