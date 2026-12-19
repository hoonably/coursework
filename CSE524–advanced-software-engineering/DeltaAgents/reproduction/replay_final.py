"""Replay local model receipts and native observations without starting a server."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory


def replay(bundle, script, variable, output, *args):
    source = Path("src2") / bundle
    with TemporaryDirectory() as tmp:
        with tarfile.open(source / "runs.tar.gz") as archive:
            archive.extractall(tmp, filter="data")
        subprocess.run(
            [sys.executable, "src2/" + script, *args],
            env={**os.environ, variable: tmp}, check=True,
        )
        if json.loads((Path(tmp) / output).read_text()) != json.loads((source / output).read_text()):
            raise ValueError(f"{bundle} replay differs from {output}")
    print(f"Verified {bundle}")


def verify_shared_subset():
    # Figure 3 restricts detections to the mutants both models exercised.
    sys.path[:0] = [str(Path(d).resolve()) for d in ("src2", "report/final/figures")]
    import gen_fig_filtering as figure

    expected = json.loads(figure.DATA.read_text())
    with TemporaryDirectory() as tmp:
        figure.ROOT = Path(tmp)
        figure.DATA = Path(tmp) / "filtering.json"
        for model, target in (("qwen", "qwen-conditional"), ("sol", "conditional-20")):
            out = Path(tmp) / ".local" / target
            with tarfile.open(f"src2/{model}-conditional/runs.tar.gz") as archive:
                archive.extractall(out, filter="data")
            if model == "sol":
                (out / "relevant").rename(out / "conditional")
        figure.extract()
        if json.loads(figure.DATA.read_text()) != expected:
            raise ValueError("Figure 3 differs from the native observations")
    print("Verified Figure 3 on the shared mutant subset.")


if __name__ == "__main__":
    replay("qwen-study", "qwen_verify.py", "DELTA_RUN_DIR", "scores.json")
    for model in ("qwen", "sol"):
        replay(model + "-conditional", "qwen_conditional.py",
               "QWEN_CONDITIONAL_DIR", "results.json", "verify")
    verify_shared_subset()
