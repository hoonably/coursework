"""Crop the six exhibits in the current ACM paper, with layout guards."""

from pathlib import Path

import pymupdf as pdf

here = Path(__file__).resolve().parent
doc = pdf.open(here.parents[1] / "publication/DeltaAgents-Report.pdf")
assert len(doc) == 5
crops = {
    "figure1": (2, (50, 78, 562, 248), "Figure 1:"),
    "figure2": (3, (315, 484, 562, 700), "8 wins"),
    "figure3": (4, (50, 380, 297, 532), "45.83 pp"),
    "table1": (2, (50, 558, 297, 678), "1,488"),
    "table2": (3, (50, 79, 563, 239), "63.97"),
    "table3": (4, (50, 79, 563, 225), "70.08"),
}
for name, (page, clip, guard) in crops.items():
    p = doc[page - 1]
    assert guard in p.get_text(clip=clip), name
    p.get_pixmap(matrix=pdf.Matrix(4, 4), clip=clip).save(
        here / "results" / (name + ".png")
    )
