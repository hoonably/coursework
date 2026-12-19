"""Bundle the stored paper demo for offline viewing."""

import base64
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCAL = HERE.parents[1] / ".local"


def uri(path, mime):
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode()


page = (HERE / "index.html").read_text()
css = (HERE / "style.css").read_text()
for font in ("noto-sans-kr", "plex-mono"):
    src = "../static/fonts/" + font + ".woff2"
    css = css.replace(src, uri(HERE / src, "font/woff2"))
page = page.replace(
    '<link rel="stylesheet" href="style.css">', "<style>" + css + "</style>"
)
scripts = []
images = {p.stem: uri(p, "image/png") for p in (HERE / "results").glob("*.png")}
scripts.append("window.paperImages=" + json.dumps(images))
LOCAL.mkdir(exist_ok=True)
out = LOCAL / "DeltaAgents-preview.html"
for src in re.findall(r'<script defer src="([^"]+)"></script>', page):
    page = page.replace(f'<script defer src="{src}"></script>', "")
    scripts.append((HERE / src).read_text())
bundle = "\n".join(
    "<script>" + s.replace("</script", r"<\/script") + "</script>" for s in scripts
)
out.write_text(page.replace("</body>", bundle + "</body>"))
# Refresh any previously exported full preview as a static copy.
previous_full = LOCAL / "DeltaAgents-full.html"
if previous_full.is_file():
    previous_full.write_text(out.read_text())
print(out)
