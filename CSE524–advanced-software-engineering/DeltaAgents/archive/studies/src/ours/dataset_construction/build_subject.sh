#!/usr/bin/env bash
set -euo pipefail

if (( $# != 4 )); then
    echo 'Usage: build_subject.sh BUILD_TREE_REV SOURCE_REV PROGRAM OUTPUT_DIR' >&2
    exit 2
fi
ours=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
bench="$ours/dataset_construction/corebench"
repo="$bench/coreutils-source"
base_rev=$1
rev=$2
program=$3
output=$(realpath -m -- "$4")
[[ $base_rev =~ ^[0-9a-f]{8}$ && $rev =~ ^[0-9a-f]{8,40}$ && $program =~ ^(seq|od|ls|cut|du)$ ]]
[[ $output = "$ours/"* && ! -e $output ]]
base="$bench/historical-builds/$base_rev/coreutils"
[[ -f $base/lib/libcoreutils.a ]]
mkdir -p -- "$output/src"
export GIT_NO_LAZY_FETCH=1
git -C "$repo" rev-parse --verify "$rev^{commit}" > "$output/revision"
git -C "$repo" show "$rev:src/$program.c" > "$output/src/$program.c"

compiler="$ours/lib/runtime_exec.sh"
common=(-std=gnu99 -O0 -g -fcommon -Wno-error -I"$base" -I"$base/lib" -I"$base/src" -I"$base/gl/lib"
        -I"$ours/lib/compat/glibc" -isystem /usr/include/x86_64-linux-gnu)
if [[ ! -f "$base/lib/config.h" && ! -f "$base/config.h" ]]; then
    headers="$output/headers"
    mkdir -p "$headers/lib"
    cp "$base/config.status" "$headers/config.status"
    cp "$base/lib/config.hin" "$headers/lib/config.hin"
    (
        cd "$headers"
        bash "$compiler" /bin/sh ./config.status --header=lib/config.h:lib/config.hin
    )
    common=(-I"$headers/lib" "${common[@]}")
fi
read -r _ _ gnulib_commit _ < <(git -C "$repo" ls-tree "$rev" gnulib) || true
if [[ -n ${gnulib_commit:-} ]]; then
    gnulib="$ours/lib/gnulib/${gnulib_commit:0:8}"
else
    gnulib="$ours/lib/gnulib/$base_rev"
fi
if [[ ! -f "$gnulib/lib/pathmax.h" && -f "$base/gnulib/lib/pathmax.h" ]]; then
    gnulib="$base/gnulib"
fi
[[ -f "$gnulib/lib/pathmax.h" ]]
common+=(-I"$gnulib/lib")
if [[ $program = ls ]]; then
    common+=(-I"$ours/lib/compat/coreutils-8.14/release")
fi
bash "$compiler" /usr/bin/clang-11 "${common[@]}" -emit-llvm -c "$output/src/$program.c" \
    -o "$output/$program.bc"
bash "$ours/dataset_construction/link_subject.sh" "$base_rev" "$output/$program.bc" "$output/src/$program"
