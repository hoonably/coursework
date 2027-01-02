# Global-Local Synergy

The entry point is `0_paper.tex`. The local style and bibliography files reproduce the paper layout. The thesis PDF begins with the article title and author list.

Build from this directory with pdfLaTeX and latexmk from TeX Live 2025. This uses the Times-compatible fonts declared by the original style.

```sh
build_dir="$(mktemp -d)"
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir="$build_dir" 0_paper.tex
printf '%s\n' "$build_dir/0_paper.pdf"
```

The repository copy is [report.pdf](../../thesis/global-local-synergy/report.pdf).
