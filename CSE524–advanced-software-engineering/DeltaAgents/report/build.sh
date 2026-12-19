#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
target=${1:-final}
case "$target" in
    final) source_dir="$root/report/final" ;;
    proposal) source_dir="$root/archive/studies/report/proposal" ;;
    all) sh "$0" proposal && exec sh "$0" final ;;
    *) echo "Usage: $0 [final|proposal|all]" >&2; exit 2 ;;
esac
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp -R "$source_dir"/. "$tmp/"
cd "$tmp"
if [ "$target" = final ] && [ -n "${ACM_TEMPLATE_DIR:-}" ]; then
    cp "$ACM_TEMPLATE_DIR/acmart.cls" "$ACM_TEMPLATE_DIR/ACM-Reference-Format.bst" .
fi
if command -v tectonic >/dev/null 2>&1; then
    tectonic --reruns 3 "$target.tex"
elif command -v latexmk >/dev/null 2>&1; then
    latexmk -pdf -interaction=nonstopmode -halt-on-error "$target.tex"
else
    echo "Install Tectonic or a TeX distribution with latexmk." >&2
    exit 1
fi
mkdir -p "$root/.local/report"
cp "$target.pdf" "$root/.local/report/"
echo "Built $root/.local/report/$target.pdf"
