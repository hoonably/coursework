"""Replay local model receipts and native observations without starting a server."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory


def replay(bundle, script, variable, output, *args):
    source = Path("results") / bundle
    with TemporaryDirectory() as tmp:
        with tarfile.open(source / "runs.tar.gz") as archive:
            archive.extractall(tmp, filter="data")
        subprocess.run(
            [sys.executable, "src/" + script, *args],
            env={**os.environ, variable: tmp}, check=True,
        )
        if json.loads((Path(tmp) / output).read_text()) != json.loads((source / output).read_text()):
            raise ValueError(f"{bundle} replay differs from {output}")
    print(f"Verified {bundle}")


if __name__ == "__main__":
    replay("qwen-study", "qwen_verify.py", "DELTA_RUN_DIR", "scores.json")
    for model in ("qwen", "sol"):
        replay(model + "-conditional", "qwen_conditional.py",
               "QWEN_CONDITIONAL_DIR", "results.json", "verify")
