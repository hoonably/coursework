"""Draw Figure 2 from the per-commit Sol and ReMT results."""

from pathlib import Path
import json

import pymupdf as pdf

HERE = Path(__file__).resolve().parent


def rgb(code):
    return tuple(c / 255 for c in bytes.fromhex(code))


def text(p, x, y, string, size=8.4, color="203544", font="tiro", align=0):
    x -= align * pdf.get_text_length(string, fontname=font, fontsize=size)
    p.insert_text((x, y), string, fontsize=size, fontname=font, color=rgb(color))


def rect(p, x, y, w, h, color):
    if w > 0:
        p.draw_rect((x, y, x + w, y + h), fill=rgb(color), color=None)


def remt_plot():
    """Table 2 pair detection rates from the Sol and ReMT per-commit logs."""
    data = json.loads((HERE / "sol-vs-remt.json").read_text())
    assert len(data) == 20
    assert [sum(r[k] for r in data.values()) for k in ("known", "sol", "remt", "slots")] == [1153, 459, 83, 14038]
    rows = []
    for key, r in data.items():
        n = r["known"]
        assert 0 <= min(r["sol"], r["remt"]) <= max(r["sol"], r["remt"]) <= n
        if n:
            label = ("Coreutils " + key if key.isdigit()
                     else key.replace("Cli-", "CLI ").replace("Csv-", "CSV "))
            rows.append((label, n, 100 * (r["sol"] - r["remt"]) / n, r["remt"], r["sol"]))
    rows.sort(key=lambda row: (-row[2], -row[1], row[0]))
    rates = [100 * sum(r[k] / r["known"] for r in data.values() if r["known"]) / len(rows)
             for k in ("sol", "remt")]
    assert [round(v, 2) for v in rates] == [63.97, 28.85]
    assert round(rates[0] - rates[1], 2) == 35.12
    assert [sum((g > 0) - (g < 0) == sign for _, _, g, *_ in rows) for sign in (1, 0, -1)] == [8, 3, 2]
    draw_rates(rows)


def draw_rates(rows):
    """Place both rates on one scale. Concentric markers denote equal rates."""
    doc = pdf.open()
    top, step = 34, 10.6
    bottom = top + len(rows) * step
    page = doc.new_page(width=256, height=bottom + 2)
    ink, slate, teal, rust = "193342", "506475", "007664", "a34122"
    left, width = 84, 113

    def marker(x, y, sol=False, tied=False):
        if sol:
            page.draw_circle((x, y), 1.7 if tied else 2.75, color=None, fill=rgb(teal))
        else:
            page.draw_circle((x, y), 3.45 if tied else 2.6, color=rgb(slate),
                             width=1.05, fill=rgb("ffffff"))

    marker(4, 7)
    text(page, 10, 10, "ReMT", 8.7, slate, "tibo")
    marker(43, 7, True)
    text(page, 49, 10, "DeltaAgents (Sol)", 8.7, teal, "tibo")
    for x, label, color in [(134, "8 wins", teal), (177, "3 ties", slate), (214, "2 losses", rust)]:
        text(page, x, 10, label, 9, color, "tibo")
    rect(page, 0, 15, 256, .55, "a9b9c2")
    text(page, 0, 28, "Commit", 8.3, ink, "tibo")
    text(page, 70, 28, "Known", 8.3, ink, "tibo", 1)
    for pct in range(0, 101, 25):
        x = left + width * pct / 100
        text(page, x, 28, f"{pct}%", 7.6, slate, align=.5)
        rect(page, x-.25, top-2, .5, bottom-top+2, "d2dce1")
    text(page, 232, 28, "ReMT", 8, slate, "tibo", 1)
    text(page, 255, 28, "Sol", 8, teal, "tibo", 1)
    for i, (label, n, gap, remt, sol) in enumerate(rows):
        y = top + step * (i + .5)
        if i and (gap > 0, gap < 0) != (rows[i-1][2] > 0, rows[i-1][2] < 0):
            rect(page, 0, y-step/2-.2, 256, .45, "a9b9c2")
        text(page, 0, y+2.7, label, 8.4, ink)
        text(page, 70, y+2.7, str(n), 8.4, slate, align=1)
        x0, x1 = [left + width * count / n for count in (remt, sol)]
        rect(page, min(x0, x1), y-.65, abs(x0-x1), 1.3, "89a4aa")
        marker(x0, y, tied=not gap)
        marker(x1, y, sol=True, tied=not gap)
        text(page, 232, y+2.7, str(remt), 8.4, slate, align=1)
        text(page, 255, y+2.7, str(sol), 8.4, teal, "tibo", 1)
    rect(page, 0, bottom+1, 256, .6, "a9b9c2")
    doc.save(HERE / "sol-vs-remt.pdf", deflate=True, no_new_id=True)


if __name__ == "__main__":
    remt_plot()
