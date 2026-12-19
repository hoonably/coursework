#!/usr/bin/env python3
"""Install and verify the repository's offline 50-commit dataset."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory

DATA = Path(__file__).resolve().parent
CACHE = DATA.parent / ".local/datasets/mutation-selection"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked_archive(directory, entry):
    path = directory / entry["path"]
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != entry["sha256"]:
        raise ValueError(f"Checksum differs for {path}")
    return path


def install_repo(directory, dest):
    entry = read(directory / "manifest.json")["source_archive"]
    archive = checked_archive(directory, entry)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with (dest.parent / ".source-install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if dest.is_dir():
            return
        with TemporaryDirectory(dir=dest.parent) as root:
            prepared = Path(root) / "source.git"
            if archive.suffix == ".bundle":
                subprocess.run(["git", "clone", "--quiet", "--bare", str(archive), str(prepared)],
                               check=True)
            else:
                with tarfile.open(archive) as bundle:
                    bundle.extractall(root, filter="data")
            prepared.rename(dest)


def install_observations(directory, cohort):
    manifest = read(directory / "manifest.json")
    archive = checked_archive(directory, manifest["archive"])
    if not cohort.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=CACHE) as tmp:
            staged = Path(tmp) / "portable-50"
            staged.mkdir()
            with tarfile.open(archive) as bundle:
                bundle.extractall(staged, filter="data")
            (staged / "cohort.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            staged.rename(cohort)
    if read(cohort / "cohort.json") != manifest:
        raise ValueError(f"Installed dataset version differs at {cohort}")
    return manifest


def verify(manifest, repos, cohort):
    totals = {}
    subjects = set()
    candidates = positives = 0
    for case in manifest["cases"]:
        uid, project = case["post"], case["project"]
        if uid in subjects:
            raise ValueError(f"Duplicate commit {uid}")
        subjects.add(uid)
        directory = cohort / case["path"]
        plan = read(directory / "plan.json")
        labels = read(directory / "labels.json")
        ids = {row["id"] for row in plan["candidates"]}
        if (plan["post"], plan["project"]) != (uid, project) or len(ids) != case["size"] or ids != set(labels):
            raise ValueError(f"Candidate population differs for {uid}")
        for phase in ("initial", "repeat"):
            for side in ("pre", "post"):
                observations = read(directory / phase / (side + ".json"))
                if set(observations["mutants"]) != ids:
                    raise ValueError(f"Frozen observation coverage differs for {uid}")
        for revision in (plan["pre"], uid):
            subprocess.run(["git", "--git-dir", str(repos[project]), "cat-file", "-e", revision + "^{commit}"],
                           check=True)
        totals[project] = totals.get(project, 0) + 1
        candidates += case["size"]
        positives += sum(row["relevant"] is True for row in labels.values())
    expected = manifest["projects"], manifest["candidates"], manifest["confirmed"]
    if (totals, candidates, positives) != expected:
        raise ValueError("Installed dataset totals differ from the pinned manifest")
    return len(subjects), candidates, positives


def install(size):
    archive_dir = DATA / "cohort-50" if size == 50 else DATA.parent / "reproduction/main"
    cohort = CACHE / f"portable-{size}"
    sources = {
        "coreutils-18": "coreutils-18",
        "commons-csv-16": "commons-csv-16",
        "commons-cli-expansion": "commons-cli-16",
    }
    repos = {project: CACHE / project / "source.git" for project in sources}
    for project, directory in sources.items():
        install_repo(DATA / directory, repos[project])
    cli = DATA / "commons-cli-16"
    table = checked_archive(cli, read(cli / "manifest.json")["active_bugs"])
    fixture = repos["commons-cli-expansion"].parent / table.name
    if not fixture.exists():
        fixture.write_bytes(table.read_bytes())
    n, candidates, positives = verify(install_observations(archive_dir, cohort), repos, cohort)
    print(f"Verified {n} commits, {candidates:,} candidates and {positives} confirmed relevant mutants.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=int, choices=(20, 50), default=50)
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE / "install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        install(args.cohort)


if __name__ == "__main__":
    main()
