"""Three-agent architecture with the recorded Coreutils 21 feedback example."""
import sys
import json
from math import hypot
from pathlib import Path
import tarfile

import pymupdf as pdf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STUDY = ROOT / "src2/context-study"
with tarfile.open(STUDY / "runs.tar.gz") as runs:
    example = json.load(runs.extractfile("relevant/21/schedule.json"))
doc = pdf.open()
p = doc.new_page(width=1200, height=306)
ink, muted, blue, green = "182f39", "465e6b", "145e8c", "086b59"
sand, sky, mint = "d6ccba", "a6c5d9", "a8c8bc"


def rgb(c):
    return tuple(x / 255 for x in bytes.fromhex(c))


def box(x, y, w, h, fill, stroke=None, r=6):
    p.draw_rect((x, y, x+w, y+h), color=rgb(stroke) if stroke else None,
                width=1.2, fill=rgb(fill), radius=r/min(w,h))


def text(x, y, s, size=20, color=muted, font="tiro", center=False):
    width = pdf.get_text_length(s, fontname=font, fontsize=size)
    if center:
        x -= width / 2
    assert x >= 0 and x + width < p.rect.width, s
    p.insert_text((x, y), s, fontsize=size, fontname=font, color=rgb(color))


def title(x, y, s, color=ink):
    text(x, y, s, 25, color, "tibo")


def line(points, color, width=1.25):
    p.draw_polyline(points, color=rgb(color), width=width, lineJoin=1)


def arrow(points, c=muted):
    x, y = points[-1]
    dx, dy = x-points[-2][0], y-points[-2][1]
    d = hypot(dx, dy)
    u, v = dx/d, dy/d
    line(points, c, 2)
    line([(x-8*u-6*v, y-8*v+6*u), (x, y), (x-8*u+6*v, y-8*v-6*u)], c, 2)


# The three actions describe the method. Only the feedback grid reports counts.
box(2, 2, 352, 248, "faf6ee", sand, 9)
box(391, 2, 400, 248, "edf5f1", mint, 9)
box(828, 2, 370, 248, "edf5fa", sky, 9)
for x, label, color in [(19, "Mutant Filtering Agent", ink),
                        (408, "Test Filtering Agent", green),
                        (845, "Feedback Agent", blue)]:
    title(x, 35, label, color)
arrow([(356, 125), (386, 125)])
arrow([(793, 125), (823, 125)])

text(19, 67, "Commit diff  /  cut.c", 21, ink)
for i, (code, fg, bg) in enumerate([
        ("- if (value == 0)", "99462c", "f8e6df"),
        ("+ if (!rhs_specified)", green, "daede6")]):
    box(18, 78+31*i, 319, 28, bg, r=3)
    text(26, 99+31*i, code, 19, fg, "cour")
text(19, 165, "+ Mutated method", 21, ink, "tibo")
line([(19, 181), (337, 181)], sand)
text(19, 209, "Select mutants likely to interact", 21, ink)
text(19, 234, "with the change.", 21, ink)

text(408, 67, "For each selected mutant and test", 21, ink)
for i, (action, condition) in enumerate([
        ("Execute", "Run if the outcome is uncertain."),
        ("Predict", "Infer the outcome if confident."),
        ("Reuse", "Keep a valid previous result.")]):
    y = 86 + i*52
    box(408, y, 95, 40, "d5ebe2", r=4)
    text(455, y+27, action, 21, green, "tibo", True)
    text(515, y+27, condition, 19.4, ink)

text(845, 67, "Keep only commit-relevant results.", 21, ink)
line([(845, 82), (1181, 82)], sky)
text(845, 109, "Coreutils 21", 21, blue, "tibo")
shown = set(map(tuple, example["shown"]))
pairs = example["pairs"][:example["probe"]]
for i, pair in enumerate(pairs):
    row, col = divmod(i, 16)
    box(845 + 14*col, 124 + 14*row, 11.7, 11.7,
        blue if tuple(pair) in shown else "c5d6e1", r=1)
text(1128, 158, f"{len(shown)} / {len(pairs)}", 26, blue, "tibo", True)
text(1128, 185, "retained", 20, muted, "tiro", True)
text(845, 233, "Two tests expose two mutants each.", 21, ink)

arrow([(1013, 250), (1013, 285), (178, 285), (178, 254)], blue)
arrow([(591, 285), (591, 254)], blue)
p.draw_circle((591, 285), 3.6, color=None, fill=rgb(blue))
box(628, 266, 348, 36, "ffffff")
text(802, 292, "Guide mutant and test selection", 22, blue, "tibo", True)

doc.save(HERE / "agent-loop.pdf", deflate=True, no_new_id=True)
if "--pdf-only" not in sys.argv:
    p.get_pixmap(matrix=pdf.Matrix(1.7, 1.7)).save(ROOT / "docs/deltaagents-pipeline.png")
