#!/usr/bin/env bash
set -euo pipefail
ours=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
[[ $# = 2 ]]
bitcode=$(realpath -e -- "$1")
out=$(realpath -m -- "$2")
[[ $out = "$ours/"* && ! -e $out ]]
config="$out.mconf"
bash "$ours/dataset_construction/mart_config.sh" "$config"
export MART_BIN="$ours/lib/mart.sh"
scope=()
if [[ -n ${MART_SCOPE:-} ]]; then
    scope_file=$(realpath -e -- "$MART_SCOPE")
    [[ $scope_file = "$ours/"* ]]
    [[ ! -e $out.mscope.json ]]
    symbols=$(bash "$ours/lib/runtime_exec.sh" /usr/bin/llvm-nm-11 --defined-only --format=posix "$bitcode")
    printf '%s\n' "$symbols" | python3 -B -c '
import json
import sys
from pathlib import Path
scope = json.loads(Path(sys.argv[1]).read_text())
names = {line.split()[0] for line in sys.stdin if line.split()}
scope["Functions"] = [name for name in scope["Functions"] if name in names]
if not scope["Functions"] and not scope["Source-Files"]:
    raise SystemExit("No requested mutation scope exists in this revision")
with Path(sys.argv[2]).open("x") as output:
    json.dump(scope, output)
' "$scope_file" "$out.mscope.json"
    scope+=(-mutant-scope "$out.mscope.json")
fi
bash "$ours/dataset_construction/run_mart.sh" "$bitcode" "$out" -no-compilation \
    -no-WM -no-COV -mutant-config "$config" "${scope[@]}"
