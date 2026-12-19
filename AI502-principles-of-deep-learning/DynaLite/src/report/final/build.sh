#!/bin/sh
set -eu

source_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
build_dir="$source_dir/../../../results/report-build"
cd "$source_dir"

case "$#:$*" in
    0:|1:final) entry=final ;;
    1:example) entry=acl_latex ;;
    *) printf 'Usage: %s [final|example]\n' "$0" >&2; exit 2 ;;
esac

texbin="$source_dir/../../../.tools/tex26/TinyTeX/bin/universal-darwin"
if [ -x "$texbin/pdflatex" ]; then
    export PATH="$texbin:$PATH"
fi
if command -v pdflatex >/dev/null 2>&1 && command -v latexmk >/dev/null 2>&1; then
    set -- latexmk
    engine=latexmk
elif command -v tectonic >/dev/null 2>&1; then
    set -- tectonic
    engine=tectonic
elif [ -x "$source_dir/../../../.tools/tectonic" ]; then
    set -- "$source_dir/../../../.tools/tectonic"
    engine=tectonic
else
    printf '%s\n' 'Install Tectonic or a TeX distribution with latexmk.' >&2
    exit 1
fi

mkdir -p "$build_dir"
work_dir=$(mktemp -d "$build_dir/.compile.XXXXXX")
trap 'find "$work_dir" -depth -delete' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

case "$engine" in
    tectonic) "$@" --outdir "$work_dir" "$entry.tex" ;;
    latexmk) "$@" -pdf -interaction=nonstopmode -halt-on-error -outdir="$work_dir" "$entry.tex" ;;
esac

mv "$work_dir/$entry.pdf" "$build_dir/$entry.pdf"
printf 'Built %s\n' "$build_dir/$entry.pdf"
