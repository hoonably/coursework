"""Emit the editable Figma Plugin API script, including typeset equations."""

import json
from pathlib import Path

import matplotlib as mpl
from matplotlib.font_manager import FontProperties
from matplotlib.path import Path as GlyphPath
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D

ROOT = Path(__file__).resolve().parent
FORMULAS = {
    "score": r"q_a=\mathrm{MajMean}_{f,k}\,\left(v_{afk}\right)",
    "winner": r"a^\star=\mathrm{arg\,max}_{a}\;q_a",
    "gap": r"d_o(s)=\mathrm{mean}_{t}\,\Vert p^s_{o,t}-p^{\mathrm{ref}}_{o,t}\Vert_2",
    "tolerance": r"\tau_o=\max\!\left(\bar{d}_{\mathrm{noise},o},\,d_{\mathrm{fine},o}\right)",
    "placement": (
        r"p_B=\min_{|s|=B}\;\frac{1}{|\mathcal{C}|}\,"
        r"\sum_{o\in\mathcal{C}}\;\mathbb{1}\,\left[\,d_o(s)>\tau_o\,\right]"
    ),
    "stop": r"p_B\leq \alpha,\quad p_B-p_{B+1}\leq \delta",
}


def typeset(expression):
    path = TextPath((0, 0), f"${expression}$", size=22, prop=FontProperties(math_fontfamily="stix"))
    bounds = path.get_extents()
    transform = Affine2D().scale(1, -1).translate(1 - bounds.x0, 1 + bounds.y1)
    commands = {
        GlyphPath.MOVETO: "M",
        GlyphPath.LINETO: "L",
        GlyphPath.CURVE3: "Q",
        GlyphPath.CURVE4: "C",
        GlyphPath.CLOSEPOLY: "Z",
    }
    pieces = []
    for vertices, code in path.iter_segments(transform=transform, simplify=False, curves=True):
        coords = "" if code == GlyphPath.CLOSEPOLY else " ".join(f"{v:.1f}" for v in vertices)
        pieces.append(commands[code] + coords)
    return dict(
        width=round(bounds.width + 2, 2),
        height=round(bounds.height + 2, 2),
        path="".join(pieces),
        tex=expression,
    )


def main():
    mpl.rcParams["mathtext.fontset"] = "stix"
    equations = {name: typeset(source) for name, source in FORMULAS.items()}
    template = (ROOT / "method_figure_figma.js").read_text()
    print(
        template.replace(
            "/* FIGURE_DATA */ null", json.dumps(dict(equations=equations), separators=(",", ":"))
        )
    )


if __name__ == "__main__":
    main()
