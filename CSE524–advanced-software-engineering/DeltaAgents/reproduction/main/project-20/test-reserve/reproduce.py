"""Reproduce the report's fixed-cohort tables from bundled observations on CPU."""

import os
import subprocess
import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[3]


def main():
    env = {**os.environ, "DELTAAGENTS_STUDY": "project-20"}
    file_order = ROOT / "reproduction/main/file-diff-ablation/run.py"
    per_mutant = ROOT / "reproduction/main/parent-evidence/full_native.py"
    for args in [
        [ROOT / "datasets/setup_50.py", "--cohort", "20"],
        [STUDY / "study.py", "prepare"],
        [STUDY / "study.py", "restore"],
        [STUDY / "evaluate.py", "verify"],
        [STUDY / "matched_controls.py", "verify"],
        [file_order, "prepare"],
        [per_mutant, "prepare"],
        [per_mutant, "prepare", "--mask-parent-status"],
        *([file_order, model, "--verify"] for model in ("qwen8", "sol")),
        *([per_mutant, "verify", "--model", model, *flags]
          for model in ("qwen8", "sol") for flags in ([], ["--mask-parent-status"])),
    ]:
        subprocess.run([sys.executable, *args], cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
