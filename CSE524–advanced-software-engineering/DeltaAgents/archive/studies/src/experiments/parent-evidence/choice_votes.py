"""Evaluate a contest using only its returned letter and gated individual grades."""
import math
from collections import Counter
from pathlib import Path

import qwen_choice as choice
from blind_order import key
from cohort_data import read, save

fusion = choice.fusion
full = fusion.full
study = fusion.study


def prepare(out):
    jobs = read(choice.OUT/"jobs.json")
    scores = full.ev.read_gzip(Path(__file__).with_name("qwen-choice-grades.json.gz"))
    votes = {}
    for shard in scores["shards"]:
        assert shard["input_digest"] == study.digest(jobs)
        for i, logits in shard["scores"]:
            row = jobs[i]
            counts = votes.setdefault((row["uid"], row["file"]), Counter())
            winner = row["candidates"][logits.index(max(logits))]
            counts.update({t: int(t == winner) for t in row["counted"]})
    inventory = read(study.WORK/"inputs.json")
    batches = read(full.OUT/"mapping.json")
    individual = {}
    for row in full.jsonl(full.model_paths("qwen8")[0]/"answers.jsonl"):
        uid, mid, ts = batches[row["key"]]
        individual.setdefault((uid, mid), {}).update(zip(ts, map(int, row["answer"]["grades"]), strict=True))
    plans = {}
    for uid, info in inventory.items():
        arms = {"vote_file": {}, "vote_mutant": {}}
        for mid, file in info["selected"].items():
            file_votes = votes[uid,file]
            assert set(file_votes) == set(info["tests"])
            cap = math.ceil(len(file_votes)/4)
            rank = sorted(file_votes, key=lambda t: (-file_votes[t], key("filter/"+t)))
            base = rank[:cap]
            threshold = file_votes[base[-1]]
            # Override the file tie-break only for unequivocal scores at the
            # top of the individual model's 0--9 scale, preserving the order
            # of all other tied tests. Tied constant mutant grades do nothing.
            g = individual[uid,mid]
            order = sorted(rank, key=lambda t: (-file_votes[t], -(file_votes[t] == threshold and g[t] == 9)))
            arms["vote_file"][mid] = base
            arms["vote_mutant"][mid] = order[:cap]
        plans[uid] = arms
    for arm in arms:
        assert sum(len(set(ts)) for row in plans.values() for ts in row[arm].values()) == 14038
    target = out/"schedules.json"
    if target.exists() and read(target) != plans:
        raise ValueError("Frozen orders changed")
    save(target, plans)


if __name__ == "__main__":
    fusion.OUT = choice.OUT/"letter-vote"
    fusion.OUT.mkdir(exist_ok=True)
    prepare(fusion.OUT)
    fusion.run()
    fusion.score(result_stem="qwen-letter-vote")
