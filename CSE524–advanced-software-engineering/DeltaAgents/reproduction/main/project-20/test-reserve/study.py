"""Load the Table 2 cohort and reconstruct test descriptions."""

import hashlib
import json
import re
import sys
from functools import cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
SWEEP = REPO / "src/ours/qwen_sweep"
FIXED = REPO / "reproduction/main"
sys.path[:0] = [str(SWEEP), str(FIXED)]
from cohort_data import CACHE, read

# The import above initializes the experiment module paths.
# isort: split
from blind_order import key
from cli_cases import ARGS, TEXT
from cohort import git
from group_baseline import repo_for

def cases():
    selected = read(HERE.parent / "commits.json")
    return [dict(c, path=str(CACHE / "portable-20" / c["path"]), portable=True) for c in selected]


@cache
def source_lines(repo, ref):
    return git(repo, "show", ref).decode(errors="replace").splitlines()


def describe(plan, repo, test):
    if plan["language"] == "C":
        prog, num = test.split()[0].split("/")
        inputs = (
            TEXT
            if prog in {"od", "tail", "cut"}
            else ["n\n", "y\n"]
            if prog in {"cp", "rm", "mv"}
            else [""]
        )
        arg, stdin = divmod(int(num), len(inputs))
        return {"program": prog, "args": ARGS[prog][arg], "stdin": inputs[stdin]}
    family, method = test.split("#")
    file = plan.get("java_tests", "src/test/java") + "/" + family.replace(".", "/") + ".java"
    lines = source_lines(repo, plan["pre"] + ":" + file)
    pattern = re.compile(r"\b(?:void|boolean)\s+" + re.escape(method) + r"\s*\(")
    start = next((i for i, line in enumerate(lines) if pattern.search(line)), None)
    excerpt = []
    if start is not None:
        for line in lines[start : start + 16]:
            if excerpt and ("@Test" in line or re.search(r"\bvoid\s+\w+\s*\(", line)):
                break
            excerpt.append(line.strip())
            if line.strip() == "}" and "{" in " ".join(excerpt):
                break
    return {
        "test_class": family.rsplit(".", 1)[-1],
        "method": method,
        "excerpt": "\n".join(excerpt)[:600],
    }
