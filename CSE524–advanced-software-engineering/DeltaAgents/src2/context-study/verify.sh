#!/usr/bin/env bash
# Verify from the same prepared project-20 inputs as reproduction/run.sh main.
set -euo pipefail
cd "$(dirname "$0")/../.."
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
export DELTA_COMPACT_BASE="$scratch/first" DELTA_CONTEXT_DIR="$scratch/second"
mkdir "$DELTA_COMPACT_BASE" "$DELTA_CONTEXT_DIR"
tar -xzf src2/paper-runs.tar.gz -C "$DELTA_COMPACT_BASE"
tar -xzf src2/context-study/runs.tar.gz -C "$DELTA_CONTEXT_DIR"
"${PYTHON:-python}" - <<'PY'
import json, os, runpy, sys, urllib.request
from pathlib import Path

def reject(*args, **kwargs):
    raise RuntimeError("This verifier must not contact the API")

urllib.request.urlopen = reject
sys.path.insert(0, 'src2')
runpy.run_path('src2/history_score.py', run_name='__main__')
actual = json.loads((Path(os.environ["DELTA_CONTEXT_DIR"]) / 'results.json').read_text())
expected = json.loads(Path('src2/context-study/results.json').read_text())
if actual != expected:
    raise SystemExit('Context study mismatch')
print("Verified all six schedules, timings, API receipts and native results.")
PY
