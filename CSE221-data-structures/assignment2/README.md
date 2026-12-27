# Assignment 2 · Device Management

A C++ implementation of a polymorphic device hierarchy and a manager that owns, searches, compares, and removes devices.

## Implementation

| Component | Purpose |
|---|---|
| [`src/device.h`](src/device.h), [`src/device.cpp`](src/device.cpp) | Base device abstraction and concrete phone, watch, ring, and earbud types |
| [`src/manager.h`](src/manager.h), [`src/manager.cpp`](src/manager.cpp) | Device collection management and duplicate-device handling |
| [`src/main.cpp`](src/main.cpp) | Executable test driver |
| [`src/Makefile`](src/Makefile) | C++17 build that writes `src/build/main` |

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
