# Practice Studies · D3.js Fundamentals

## Abstract

This collection records small, isolated experiments with the D3.js rendering model. Each study concentrates on one technique so geometry, scales, data binding, interaction, transition, and preprocessing can be examined independently.

## Study Index

| Study | Focus | Entry point |
|---|---|---|
| 1 | SVG primitives and composition | [`src/1_SVG_shapes/`](src/1_SVG_shapes/) |
| 2 | Scales, axes, and line generation | [`src/2_line_chart/`](src/2_line_chart/) |
| 3 | Multivariate bubble encoding | [`src/3_bubble_chart/`](src/3_bubble_chart/) |
| 4 | Stacked bar construction | [`src/4_stacked_bar_chart/`](src/4_stacked_bar_chart/) |
| 5 | HTML DOM data binding | [`src/5_html_dom_binding/`](src/5_html_dom_binding/) |
| 6 | Pointer-driven interaction | [`src/6_interactivity/`](src/6_interactivity/) |
| 7 | Animated data transitions | [`src/7_transition/`](src/7_transition/) |
| 8 | CSV parsing and preprocessing | [`src/8_preprocessing/`](src/8_preprocessing/) |

Small demonstration datasets remain beside the studies that consume them. Study 8 also references the course-level dataset documented in [`../src/data/README.md`](../src/data/README.md).

## Reproduction

Run the server from the `CSE468-information-visualization/` directory so both local and shared data paths remain available:

```bash
python3 -m http.server 8000
```

Then open a study such as [http://localhost:8000/practice/src/3_bubble_chart/](http://localhost:8000/practice/src/3_bubble_chart/).
