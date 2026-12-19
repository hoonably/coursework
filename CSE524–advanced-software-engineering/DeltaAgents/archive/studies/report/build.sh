#!/bin/sh
set -eu

report_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
target=${1:-all}
case "$target" in
    proposal|final) targets="$target" ;;
    all) targets="proposal final" ;;
    *) echo "Usage: $0 [proposal|final|all]" >&2; exit 2 ;;
esac

for name in $targets; do
    (
        cd "$report_dir/$name"
        if command -v tectonic >/dev/null 2>&1; then
            # The final report needs BibTeX and its cross-references resolved.
            # Fixed passes avoid a spurious .bbl rerun loop in Tectonic.
            if [ "$name" = final ]; then
                tectonic --reruns 3 --outdir ../../docs "$name.tex"
            else
                tectonic --outdir ../../docs "$name.tex"
            fi
        elif command -v latexmk >/dev/null 2>&1; then
            latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=../../docs "$name.tex"
        else
            echo "Install Tectonic or a TeX distribution with latexmk." >&2
            exit 1
        fi
    )
done
