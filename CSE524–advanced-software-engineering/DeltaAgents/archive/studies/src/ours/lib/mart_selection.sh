#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "${BASH_SOURCE[0]}")/runtime_exec.sh" /home/MART/build/tools/mart-selection "$@"
