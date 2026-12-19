"""Bundle model decisions and verification summaries without API keys or prompts."""

import gzip
import json
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
out = here.parent / ".local/src2"
file = here / "decisions.json.gz"
if sys.argv[1] == "save":
    data = {}
    for model in ["sol", "qwen8"]:
        cases = [p for p in (out / model).iterdir() if p.is_dir()]
        assert len(cases) == 20
        for d in sorted(cases):
            assert (d / "schedule.json").exists() and (d / "verification.json").exists()
            for p in sorted(d.glob("*.json")):
                data[str(p.relative_to(out))] = json.loads(p.read_text())
    file.write_bytes(
        gzip.compress(
            json.dumps(data, separators=(",", ":")).encode(), mtime=0
        )
    )
elif sys.argv[1] == "restore":
    data = json.loads(gzip.decompress(file.read_bytes()))
    for rel, v in data.items():
        p = (out / rel).resolve()
        assert out.resolve() in p.parents and p.suffix == ".json"
        if p.exists():
            if json.loads(p.read_text()) != v:
                raise ValueError("Existing output differs: " + rel)
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(v))
else:
    raise ValueError("save or restore")
