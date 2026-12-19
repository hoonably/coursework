"""Create an isolated, resumable GPU run tree from the paper sources."""

import argparse
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parent
LAYOUT = {
    "aloha/inputs": "aloha-inputs",
    "aloha/action-calibration": "aloha-action",
    "aloha/single-stage": "aloha-single",
    "aloha/reference-redraws": "aloha-reference",
    "robocasa/planner": "robocasa",
    "common": "common",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="New workspace directory, the launcher's PAPER_RUNS"
    )
    args = parser.parse_args()
    target = args.directory.expanduser().resolve()
    target.mkdir(parents=True, exist_ok=False)
    for original, staged in LAYOUT.items():
        shutil.copytree(
            ROOT / original, target / staged, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
        )
    shutil.copytree(
        ROOT / "robocasa/diagnostics",
        target / "diagnostics",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    shutil.copy2(ROOT / "run.sh", target / "run.sh")
    inputs = target / "aloha-inputs"
    shutil.copytree(ROOT.parents[1] / "data/aloha", inputs, dirs_exist_ok=True)
    action = target / LAYOUT["aloha/action-calibration"]
    shutil.copy2(inputs / "reference.json", action / "reference.json")
    shutil.copy2(inputs / "action-selection.json", action / "selection.json")
    scanner = target / "common/search_value.cpp"
    for key in ("aloha/single-stage", "robocasa/planner"):
        shutil.copy2(scanner, target / LAYOUT[key] / scanner.name)
    import hashlib

    files = sorted(f for f in target.rglob("*") if f.is_file())
    (target / "checksums.sha256").write_text(
        "".join(
            f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(target)}\n" for f in files
        )
    )
    print(target / "run.sh")


if __name__ == "__main__":
    main()
