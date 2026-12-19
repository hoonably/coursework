#!/usr/bin/env bash
set -euo pipefail

construction=ours/dataset_construction
bench="$construction/corebench"
out=ours/.corebench-work/fresh-static
export MART_PROFILE=pilot MART_MEMORY_MAX=4G MART_TIMEOUT=20m GIT_NO_LAZY_FETCH=1 STATIC_ONLY=1
plans=()
for item in ae571715_a6a447fc:cut cfe1040c_f7f398a1:du ec48bead_be7932e8:cut 3e466ad0_b54b47f9:cut; do
    case_id=${item%:*}
    program=${item#*:}
    intro=${case_id%_*}
    fixed=${case_id#*_}
    path="$out/$intro"
    parent=$(git -C "$bench/coreutils-source" rev-parse "$intro^")
    echo "=== $case_id $program"
    for role in pre post; do
        rev=$intro
        [[ $role == post ]] || rev=$parent
        if [[ ! -x $path/$role/src/$program ]]; then
            bash "$construction/build_subject.sh" "$intro" "$rev" "$program" "$path/$role"
        fi
    done
    if [[ ! -f $path/regression-status.txt ]]; then
        expected=(0 1 0)
        builds=("$path/pre" "$path/post" "$bench/historical-builds/$fixed/coreutils")
        for i in 0 1 2; do
            status=0
            (ulimit -v 524288; timeout 15s bash "$construction/check_regression.sh" "$case_id" "${builds[$i]}") || status=$?
            printf '%s %s\n' "${builds[$i]}" "$status"
            [[ $status = "${expected[$i]}" ]]
        done > "$path/regression-check.tmp"
        mv "$path/regression-check.tmp" "$path/regression-status.txt"
    fi
    export MART_PROFILE=pilot
    case $intro in
        ec48bead) export MART_PROFILE=comparisons-constants ;;
        3e466ad0) export MART_PROFILE=compact-pilot ;;
    esac
    export MART_SCOPE="$bench/cases/$program-fresh-static.mscope.json"
    for role in pre post; do
        if [[ ! -f $path/$role-mart.complete ]]; then
            bash "$construction/mutate_subject.sh" "$path/$role/$program.bc" "$path/$role-mart"
            touch "$path/$role-mart.complete"
        fi
    done
    if [[ ! -f $path/case-static/case.json ]]; then
        bash "$construction/finish_case.sh" "$case_id" "$program" "$path/pre" "$path/post" \
            "$path/pre-mart" "$path/post-mart" "$path/case-static"
    fi
    plans+=(--plan "$path/case-static/case.json")
done
python3 -B -m ours.dataset_construction.label "${plans[@]}" --output "$out/labeled"