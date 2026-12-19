"""Frozen source-level mutant cohort and predeclared sweep protocol."""
import csv
import hashlib
import json
import math
import sys
import tarfile
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "history_selection"))
from cohort import CACHE, PROJECTS, repository, save
from ours.llm_augmentation.semantics import HistoricalSource

ARCHIVE = SRC / "history_selection/results/full-cohort"
WORK = CACHE / "qwen8b-semantic-sweep"
REPORT = SRC / "ours/qwen_sweep/results"
MODEL_ID = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
RADII = (6, 12, 24)
EXTRA = (0, 24, 55)
DEPTHS = (2, 4, 6, 10)
TREES = (100, 500, 3000)
PATIENCES = (10, 25, 50)
BATCH = 80
PORTABLE = CACHE / "portable-50"


def cli_repository():
    prepared = CACHE / "commons-cli-expansion" / "source.git"
    return prepared if prepared.is_dir() else CACHE.parents[2] / "third_party/commons-cli-history"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def prepare():
    archive = ARCHIVE / "observations.tar.gz"
    checksum = read(ARCHIVE / "provenance.json")["evidence_sha256"]
    if digest(archive) != checksum:
        raise ValueError("Frozen observations checksum mismatch")
    with (ARCHIVE / "commits.csv").open() as f:
        cases = list(csv.DictReader(f))
    if len(cases) != 34:
        raise ValueError("Expected original 34 cases")
    inputs = WORK / "frozen" / checksum
    with tarfile.open(archive) as tar:
        for c in cases:
            key = c["project"] + "/" + c["post"][:12]
            for name in ("plan.json", "evaluation.json"):
                member = tar.getmember(key + "/" + name)
                value = json.load(tar.extractfile(member))
                if value["post"] != c["post"]:
                    raise ValueError("Archive case mismatch")
                if name == "evaluation.json":
                    value = {k: v["relevant"] for k, v in value["labels"].items()}
                save(inputs / key / name, value)
    projects = []
    for project in PROJECTS:
        repo = repository(project)
        source = HistoricalSource(repo, ["src" if project == PROJECTS[0] else "src/main/java"])
        group = []
        for c in (v for v in cases if v["project"] == project):
            path = inputs / project / c["post"][:12]
            p = read(path / "plan.json")
            ids = [r["id"] for r in p["candidates"]]
            labels = read(path / "evaluation.json")
            if (set(ids) != set(labels) or len(ids) != int(c["paired_mutants"])
                    or len(set(ids)) != len(ids) or sum(y is True for y in labels.values()) != int(c["positives"])
                    or sum(y is None for y in labels.values()) != int(c["unknown"])):
                raise ValueError(f"Frozen candidate/label mismatch at {path}")
            message, mcut = source.git("show", "-s", "--format=%B", p["post"], limit=2048)
            diff, dcut = source.git("diff", "--no-ext-diff", "--no-textconv", "--no-renames",
                                    p["pre"], p["post"], "--", *source.roots, limit=24000)
            if not diff.strip():
                raise ValueError(f"No production diff at {path}")
            save(path / "evidence.json", dict(commit_message=message, production_diff=diff,
                                               message_truncated=mcut, diff_truncated=dcut))
            for row in p["candidates"]:
                line = source.lines(p["post"], row["file"])[row["line"] - 1].encode()
                col = row["column"]
                if line[col:col+len(row["original"])] != row["original"].encode():
                    raise ValueError("Frozen mutation no longer matches source")
            group.append(dict(project=project, post=p["post"], case=p["case"], date=int(p["date"]),
                              size=len(ids), path=str(path)))
        group.sort(key=lambda c: (c["date"], c["post"]))
        n = len(group)
        for i, item in enumerate(group):
            item["split"] = ("history" if i < n // 2 else
                             "development" if i < n - math.ceil(n * .2) else "holdout")
        projects.extend(group)
    if sum(c["size"] for c in projects) != 3464:
        raise ValueError("Expected 3464 mutants")
    return projects, checksum


def make_protocol():
    cases, checksum = prepare()
    files = [Path(__file__), Path(__file__).with_name("extract.py"),
             SRC / "ours/llm_augmentation/semantics.py", SRC / "ours/llm_augmentation/pipeline.py"]
    identity = dict(archive=checksum, model=MODEL_ID, revision=REVISION, radius=RADII, extra=EXTRA,
                    source_hashes={p.name: digest(p) for p in files})
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    work = WORK / key
    save(work / "protocol.json", dict(identity=identity, cases=cases, depths=DEPTHS, trees=TREES,
             patiences=PATIENCES, budget=10, random_seed=2021, batch=BATCH,
             primary="total confirmed hits on chronological development commits at min(10,n); ties prefer fewer LLM calls then smaller context and simpler trees",
             split="Per project first floor(n/2) history, last ceil(n/5) holdout, middle development. Expanding chronological development; score fixed holdout from pre-holdout history."))
    return work
