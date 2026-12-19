"""Restore historical relative paths in a fresh directory alongside the repository."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("destination", type=Path)
dest = parser.parse_args().destination.resolve()
if dest.is_relative_to(ROOT) or dest.exists():
    parser.error("choose a new directory outside the repository")

entries = subprocess.check_output(["git", "ls-files", "-co", "--exclude-standard", "-z"], cwd=ROOT)
paths = {Path(os.fsdecode(p)) for p in entries.split(b"\0") if p}
dest.mkdir(parents=True)
for path in sorted(paths):
    src = ROOT / path
    if path.parts[0] == "archive":
        continue
    target = dest / path
    if src.is_symlink() and src.is_dir():
        shutil.copytree(src, target, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    elif src.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)
shutil.copytree(ROOT / "archive/studies", dest, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
print(dest)
