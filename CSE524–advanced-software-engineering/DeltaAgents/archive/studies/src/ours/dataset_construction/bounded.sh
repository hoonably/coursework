#!/usr/bin/env bash
set -euo pipefail
[[ $# -ge 2 ]]
workspace=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
output=$(realpath -e -- "$1")
shift
[[ -d $output && $output = "$workspace/"* ]]
mkdir -p -- "$output/tmp"
export TMPDIR="$output/tmp" OMP_NUM_THREADS=1 MAKEFLAGS=-j1
cd -- "$output"

# A fixed scope permits one MART generation or feature extraction at a time.
if systemctl --user is-failed --quiet mudelta-mart.scope; then
    systemctl --user reset-failed mudelta-mart.scope
fi
systemd-run --user --scope --quiet --collect --unit=mudelta-mart \
    --property="MemoryMax=${MART_MEMORY_MAX:-4G}" --property=MemorySwapMax=0 -- \
    bash -c '
        set -euo pipefail
        IFS= read -r process_cgroup < /proc/self/cgroup
        cgroup="/sys/fs/cgroup/${process_cgroup#0::}"
        limit=$(cat "$cgroup/memory.max")
        swap=$(cat "$cgroup/memory.swap.max")
        [[ $limit =~ ^[0-9]+$ && $swap = 0 ]]
        printf "memory.max=%s\nmemory.swap.max=%s\n" "$limit" "$swap" > cgroup-limits.txt
        status=0
        /usr/bin/time -v -o resources.txt timeout --kill-after=20s "$@" || status=$?
        cat "$cgroup/memory.peak" > memory-peak-bytes.txt
        cat "$cgroup/memory.events" > memory-events.txt
        exit "$status"
    ' scope "${MART_TIMEOUT:-2h}" "$@"
