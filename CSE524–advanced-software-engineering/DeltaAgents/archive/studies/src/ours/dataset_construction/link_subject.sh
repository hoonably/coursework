#!/usr/bin/env bash
set -euo pipefail
ours=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
[[ $# = 3 && $1 =~ ^[0-9a-f]{8}$ ]]
base="$ours/dataset_construction/corebench/historical-builds/$1/coreutils"
bitcode=$(realpath -e -- "$2")
output=$(realpath -m -- "$3")
[[ $bitcode = "$ours/"* && $output = "$ours/"* ]]
version=()
if [[ ${output##*/} = ls ]]; then
    version+=("$base/src/ls-ls.o")
fi
if [[ -f $base/src/libver.a ]]; then
    version+=("$base/src/libver.a")
elif [[ -f $base/src/version.o ]]; then
    version+=("$base/src/version.o")
fi
bash "$ours/lib/runtime_exec.sh" /usr/bin/clang-11 -O0 -no-pie "$bitcode" \
    -Wl,--start-group "${version[@]}" "$base/lib/libcoreutils.a" -Wl,--end-group -lm -lrt -o "$output"
