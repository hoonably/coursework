"""The four fixed schedules used by the Table 2 controls."""

import math
from pathlib import Path

# rounds initializes the shared study module paths.
from rounds import OUT, read, study
import group_baseline as groups
import matched_controls as mc
from baseline_policy import lexical_policy
from selection import history_vectors

DEST = OUT / "comparators"
FIXED = ("parent", "overlap", "retrieval", "group")


def fixed(c, name, packets=None):
    p = Path(c["path"])
    src = read(p / "plan.json")
    pre = read(p / "initial/pre.json")
    tests = sorted(t for t, v in pre["original"].items() if v is not None)
    vectors = history_vectors(pre)
    sel = [
        m["id"]
        for m in sorted(
            src["candidates"],
            key=lambda m: (-len(vectors[m["id"]]["killed"]), m["distance"], m["id"]),
        )[:20]
    ]
    repo = study.repo_for(c)
    if name == "parent":
        return {
            i: sorted(
                tests,
                key=lambda t: (
                    t not in vectors[i]["killed"],
                    t not in vectors[i]["reached"],
                    study.key("filter/" + t),
                ),
            )[: math.ceil(len(tests) / 4)]
            for i in sel
        }
    if name == "overlap":
        return lexical_policy(src, repo, tests, sel)
    if name == "retrieval":
        return mc.retrieval(src, repo, tests, sel)
    _, _, ids, buckets, jobs, mapping = packets[c["post"]]
    assert sel == ids
    answers = [
        read(DEST / "answers" / f"{c['post']}-{i}.json") for i in range(len(jobs))
    ]
    return groups.group_order(buckets, sel, answers, mapping)
