# Global-Local Synergy

The entry point is `0_paper.tex`. The local style and bibliography files reproduce the paper layout. The thesis PDF begins with the article title and author list.

Build from this directory with Tectonic 0.15.0.

```sh
build_dir="$(mktemp -d)"
tectonic -X compile 0_paper.tex --outdir "$build_dir"
printf '%s\n' "$build_dir/0_paper.pdf"
```

The repository copy is [report.pdf](../../thesis/global-local-synergy/report.pdf).
