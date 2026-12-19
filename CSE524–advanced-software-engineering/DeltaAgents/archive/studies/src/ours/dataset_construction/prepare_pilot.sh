#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 ]]; then
    echo 'Usage: prepare_pilot.sh NEW_OUTPUT_DIR' >&2
    exit 2
fi
ours=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
construction="$ours/dataset_construction"
bench="$construction/corebench"
repo="$bench/coreutils-source"
output=$(realpath -m -- "$1")
[[ $output = "$ours/.corebench-work/"* && ! -e $output ]]
mkdir -p -- "$output"
export MART_PROFILE=pilot MART_MEMORY_MAX=4G MART_TIMEOUT=20m
export GIT_NO_LAZY_FETCH=1

plans=()
for item in 86e4b778_a860ca32:seq 84457c49_a04ddb8d:ls 77f89d01_2238ab57:seq 3786fb6d_76f606a9:seq; do
    case_id=${item%:*}
    program=${item#*:}
    intro=${case_id%_*}
    fixed=${case_id#*_}
    parent=$(git -C "$repo" rev-parse "$intro^")
    path="$output/$intro"
    bash "$construction/build_subject.sh" "$intro" "$parent" "$program" "$path/pre"
    bash "$construction/build_subject.sh" "$intro" "$intro" "$program" "$path/post"
    bash "$construction/check_regression.sh" "$case_id" "$path/pre"
    status=0
    bash "$construction/check_regression.sh" "$case_id" "$path/post" || status=$?
    [[ $status = 1 ]]
    bash "$construction/check_regression.sh" "$case_id" "$bench/historical-builds/$fixed/coreutils"
    export MART_SCOPE="$bench/cases/$program-pilot.mscope.json"
    for role in pre post; do
        bash "$construction/mutate_subject.sh" "$path/$role/$program.bc" "$path/$role-mart"
    done
    bash "$construction/finish_case.sh" "$case_id" "$program" "$path/pre" "$path/post" \
        "$path/pre-mart" "$path/post-mart" "$path/case"
    plans+=(--plan "$path/case/case.json")
done
cd "$(dirname "$ours")"
python3 -B -m ours.dataset_construction.label "${plans[@]}" --output "$output/labeled"
python3 -B -m ours.llm_augmentation.pipeline preflight \
    --dataset "$output/labeled/dataset" --sites "$output/labeled/sites" > "$output/preflight.json"
