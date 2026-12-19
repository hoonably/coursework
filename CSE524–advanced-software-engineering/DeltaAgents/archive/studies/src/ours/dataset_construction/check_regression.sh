#!/usr/bin/env bash
set -euo pipefail

ours=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
[[ $# = 2 && $1 =~ ^[0-9a-f]{8}_[0-9a-f]{8}$ ]]
build=$(realpath -e -- "$2")
[[ $build = "$ours/"* && -d $build/src ]]
test="$ours/dataset_construction/corebench/corebenchx/corebench/subjects/coreutils/tests/$1/regression.sh"
scratch=$(mktemp -d -- "$ours/.corebench-work/corebench-regression.XXXXXXXX")
export TMPDIR="$scratch" TERM=xterm LC_ALL=C
cd -- "$scratch"
# The official scripts pass this relative path unquoted.
ln -s -- "$build" version
printf 'Regression log directory: %s\n' "$scratch"
sh "$test" version > stdout.log 2> stderr.log
