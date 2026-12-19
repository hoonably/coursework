#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin=${PYTHON:-python3}
study=reproduction/main/project-20/test-reserve

main_study() {
    "$python_bin" datasets/setup_50.py --cohort 20
    "$python_bin" "$study/study.py" prepare
    "$python_bin" src2/tables.py
    "$python_bin" reproduction/replay_final.py
    PYTHON="$python_bin" bash src2/context-study/verify.sh
    "$python_bin" reproduction/verify_report.py
}
fixed_study() {
    "$python_bin" "$study/reproduce.py"
    "$python_bin" "$study/timing.py"
    "$python_bin" reproduction/main/check_tables.py
}
graph_study() {
    "$python_bin" reproduction/appendix/graph-context/graph_audit.py verify
    "$python_bin" reproduction/appendix/graph-context/model_results.py --verify
    "$python_bin" datasets/setup_50.py --cohort 20
    "$python_bin" "$study/study.py" prepare
    "$python_bin" "$study/study.py" restore
    "$python_bin" reproduction/appendix/kill-matrix-completion/direct.py prepare
    "$python_bin" reproduction/appendix/kill-matrix-completion/direct.py verify
}
build_report() {
    "$python_bin" reproduction/verify_report.py
    bash report/build.sh final
}
case "${1:-main}" in
    main) main_study ;;
    fixed) fixed_study ;;
    appendix|graph) graph_study ;;
    report) build_report ;;
    all) main_study; fixed_study; graph_study; build_report ;;
    *) echo "Usage: bash reproduction/run.sh [main|fixed|appendix|report|all]" >&2; exit 2 ;;
esac
