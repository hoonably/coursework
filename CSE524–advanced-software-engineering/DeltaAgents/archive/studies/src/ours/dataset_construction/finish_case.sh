#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 7 ]]; then
    echo 'Usage: finish_case.sh CASE PROGRAM PRE_BUILD POST_BUILD PRE_MART POST_MART OUTPUT' >&2
    exit 2
fi
ours=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
bench="$ours/dataset_construction/corebench"
case_id=$1
program=$2
[[ $case_id =~ ^[0-9a-f]{8}_[0-9a-f]{8}$ && $program =~ ^(seq|od|ls|cut|du)$ ]]
pre_build=$(realpath -e -- "$3")
post_build=$(realpath -e -- "$4")
pre_mart=$(realpath -e -- "$5")
post_mart=$(realpath -e -- "$6")
output=$(realpath -m -- "$7")
for directory in "$pre_build" "$post_build" "$pre_mart" "$post_mart" "$output"; do
    [[ $directory = "$ours/.corebench-work/"* ]]
done
tests="$bench/cases/$case_id.tests.json"
fixed="$bench/historical-builds/${case_id#*_}/coreutils/src/$program"
[[ -f $tests && -x $fixed && ! -e "$output/case.json" ]]
shopt -s nullglob
pre_files=("$pre_mart"/mart-out-*/mutantsInfos.json)
post_files=("$post_mart"/mart-out-*/mutantsInfos.json)
(( ${#pre_files[@]} == 1 && ${#post_files[@]} == 1 ))
pre_dir=$(dirname "${pre_files[0]}")
post_dir=$(dirname "${post_files[0]}")
mkdir -p "$output/"{pre,post,selection}
for role in pre post; do
    dir="$pre_dir"
    [[ $role == pre ]] || dir="$post_dir"
    if [[ ! -x $output/$role/$program ]]; then
        bash "$ours/dataset_construction/link_subject.sh" "${case_id%_*}" \
            "$dir/$program.OptMetaMu.bc" "$output/$role/$program"
    fi
done
features="$post_dir/Selection.out/mutants-features.csv"
if [[ ! -s $features ]]; then
    bash "$ours/dataset_construction/bounded.sh" "$output/selection" \
        "$ours/lib/mart_selection.sh" "$post_dir" -dump-features -no-selection
fi
cd "$(dirname "$ours")"
pairs="$output/paired-mutants.jsonl"
pair_options=()
if [[ ${STATIC_ONLY:-0} = 1 ]]; then
    pair_options+=(--static-only)
fi
if [[ ! -s $pairs ]]; then
    python3 -B -m ours.dataset_construction.pair_mart --pre "$pre_dir" --post "$post_dir" \
        --pre-build "$pre_build" --post-build "$post_build" --program "$program" \
        --pre-executable "$output/pre/$program" --post-executable "$output/post/$program" \
        --features "$features" --output "$pairs" --limit "${PAIR_CANDIDATES:-65}" "${pair_options[@]}"
fi
python3 -B - "$case_id" "$program" "$tests" "$fixed" "$pre_build" "$post_build" "$output" "$pairs" <<'PY'
import json
import subprocess
import sys
from pathlib import Path
from ours.dataset_construction.label import DEFAULT_REPO, OURS

case, program, tests, fixed, pre, post, output, pairs = sys.argv[1:]
pre, post, output = map(Path, (pre, post, output))
fixed_revision = subprocess.check_output(
    ["git", "-C", DEFAULT_REPO, "rev-parse", case.split("_")[1]], text=True
).strip()
selector = OURS / "dataset_construction" / "select_mutant.sh"
plan = {
    "case": case, "tests": tests, "paired_mutants": pairs,
    "pre_revision": (pre / "revision").read_text().strip(),
    "post_revision": (post / "revision").read_text().strip(),
    "fixed_revision": fixed_revision,
    "pre_command": [str(pre / "src" / program)], "post_command": [str(post / "src" / program)],
    "fixed_command": [fixed],
    "pre_meta_command": [str(selector), str(output / "pre" / program), "0"],
    "post_meta_command": [str(selector), str(output / "post" / program), "0"],
}
(output / "case.json").write_text(json.dumps([plan], indent=2) + "\n", encoding="utf-8")
PY
