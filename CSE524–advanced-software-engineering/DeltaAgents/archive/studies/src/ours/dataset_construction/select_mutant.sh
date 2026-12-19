#!/usr/bin/env bash
set -euo pipefail
[[ $# -ge 2 && $2 =~ ^[0-9]+$ ]]
program=$1
export MART_SELECTED_MUTANT_ID=$2
shift 2
exec "$program" "$@"
