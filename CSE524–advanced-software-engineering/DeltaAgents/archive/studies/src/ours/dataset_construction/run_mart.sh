#!/usr/bin/env bash
set -euo pipefail

if (( $# < 2 )); then
    echo "Usage: bash ours/run_mart.sh <input.bc> <new-output-directory> [MART options...]" >&2
    exit 2
fi

workspace="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
bitcode="$(realpath -e -- "$1")"
output="$(realpath -m -- "$2")"
shift 2
for path in "$bitcode" "$output"; do
    if [[ $path != "$workspace/"* ]]; then
        echo "Input and output must be descendants of $workspace" >&2
        exit 2
    fi
done
if [[ ! -f $bitcode || -e $output ]]; then
    echo "Expected an existing bitcode file and a new output directory" >&2
    exit 2
fi

mart="$(command -v "${MART_BIN:-mart}")"
mart="$(realpath -e -- "$mart")"
mkdir -- "$output"
mkdir -- "$output/tmp"
bash "$(dirname "${BASH_SOURCE[0]}")/bounded.sh" "$output" "$mart" "$bitcode" "$@"
