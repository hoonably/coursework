#!/usr/bin/env bash

set -u

SOURCE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SOURCE_DIR/.." && pwd)"
BUILD_DIR="$(mktemp -d "${TMPDIR:-/tmp}/tsp-large.XXXXXX")"
CXX="${CXX:-clang++}"
CXXFLAGS=(-std=c++17 -O2)
SOURCES=(Greedy.cpp MST.cpp)

cleanup() {
  rm -rf "$BUILD_DIR"
}
trap cleanup EXIT

status=0
for source in "${SOURCES[@]}"; do
  executable="$BUILD_DIR/${source%.cpp}"
  if "$CXX" "${CXXFLAGS[@]}" -DTSP_LARGE_INSTANCE "$SOURCE_DIR/$source" -I"$SOURCE_DIR" -o "$executable" -lm; then
    if ! (
      cd "$PROJECT_ROOT" || exit 1
      "$executable"
    ); then
      echo "Execution failed: $source" >&2
      status=1
    fi
  else
    echo "Compilation failed: $source" >&2
    status=1
  fi
done

python3 "$SOURCE_DIR/_make_summary.py" || status=1
python3 "$SOURCE_DIR/_visualize_tsp_paths.py" || status=1

exit "$status"
