#!/usr/bin/env bash
set -euo pipefail

ours=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
images="$ours/lib/mart-image"
runtime="$ours/lib/mart-runtime"
mkdir -p "$runtime"
for layer in "$images/"[0-6].tar.gz; do
    printf 'Extracting %s\n' "$layer"
    tar -xzf "$layer" -C "$runtime" --no-same-owner --no-same-permissions \
        --anchored --exclude='dev/*' --exclude='proc/*' --exclude='sys/*' \
        --no-anchored --exclude='*/.wh.*'
done
test -x "$runtime/home/MART/build/tools/mart"
