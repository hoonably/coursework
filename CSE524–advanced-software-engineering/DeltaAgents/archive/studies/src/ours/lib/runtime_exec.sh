#!/usr/bin/env bash
set -euo pipefail

lib=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
ours=$(dirname "$lib")
runtime="$lib/mart-runtime"
historical="$ours/dataset_construction/corebench/historical-builds"
work="$ours/.corebench-work"
mkdir -p "$runtime/workspace/"{.corebench-work,dataset_construction/corebench/historical-builds,lib/compat,lib/gnulib}
mkdir -p "$runtime/dev" "$runtime/proc"
touch "$runtime/dev/null" "$runtime/dev/urandom"
directory=$(pwd -P)
if [[ $directory = "$work" || $directory = "$work/"* ]]; then
    directory="/workspace${directory#"$ours"}"
else
    directory=/workspace
fi
arguments=()
for argument in "$@"; do
    arguments+=("${argument//"$ours"/\/workspace}")
done
scratch=/workspace/.corebench-work
if [[ ${TMPDIR:-} = "$ours/"* ]]; then
    scratch="/workspace${TMPDIR#"$ours"}"
fi
exec unshare -Urnmfp bash -c '
    set -euo pipefail
    root=$1
    shift
    mount --make-rprivate /
    mount --bind "$root" "$root"
    mount -o remount,bind,ro "$root"
    mount --bind "$1" "$root/workspace/.corebench-work"
    mount --bind "$2" "$root/workspace/dataset_construction/corebench/historical-builds"
    mount -o remount,bind,ro "$root/workspace/dataset_construction/corebench/historical-builds"
    mount --bind "$3" "$root/workspace/lib/compat"
    mount -o remount,bind,ro "$root/workspace/lib/compat"
    mount --bind "$4" "$root/workspace/lib/gnulib"
    mount -o remount,bind,ro "$root/workspace/lib/gnulib"
    mount --bind /dev/null "$root/dev/null"
    mount --bind /dev/urandom "$root/dev/urandom"
    mount -t proc proc "$root/proc"
    shift 4
    exec chroot "$root" /usr/bin/env -i PATH=/usr/bin:/bin LC_ALL=C HOME=/tmp \
        "TMPDIR=$1" /bin/sh -c '\''cd "$1"; shift; exec "$@"'\'' runtime "${@:2}"
' isolate "$runtime" "$work" "$historical" "$lib/compat" "$lib/gnulib" "$scratch" "$directory" "${arguments[@]}"
