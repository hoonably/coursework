#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin=${PYTHON:-python3}
if [[ ${1:-main} != main || $# -gt 1 ]]; then
    echo "Usage: bash reproduction/run.sh [main]" >&2
    exit 2
fi
"$python_bin" datasets/setup_50.py --cohort 20
"$python_bin" src2/tables.py
"$python_bin" reproduction/replay_final.py
"$python_bin" reproduction/verify_report.py
