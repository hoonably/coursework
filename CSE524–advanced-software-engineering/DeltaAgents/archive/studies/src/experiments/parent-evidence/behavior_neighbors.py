"""Pool noisy file-level Qwen votes across tests with similar parent behavior."""
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import qwen_choice as choice
from blind_order import key
from cohort_data import read
from paired_review import frozen

fusion=choice.fusion
full=fusion.full
study=choice.study


def features(desc):
    result = Counter()
    if "args" in desc:
        args = desc["args"]
        result["args="+json.dumps(args)] += 3
        for token in args:
            result["arg="+token] += 1
        result["stdin="+desc["stdin"]] += 1
    else:
        result["class="+desc["test_class"]] += 1
        for word in re.findall(r"[A-Za-z][a-z]+|[A-Z]+|\d+",desc["method"]+" "+desc["excerpt"]):
            result["word="+word.lower()] += 1
    return result


def smooth(scores, similarities):
    # Use the square root of the suite size as the neighborhood size and
    # reserve one third of each score for the candidate's direct judgments.
    np.fill_diagonal(similarities,0)
    n = len(scores)
    size = min(n-1,math.ceil(math.sqrt(n)))
    neighbors = np.argsort(-similarities,axis=1,kind="stable")[:,:size]
    strength = np.take_along_axis(similarities,neighbors,axis=1)**2
    weights = strength.sum(axis=1)
    neighbor_scores = np.divide((scores[neighbors]*strength).sum(axis=1),weights,
                                out=scores.copy(),where=weights>0)
    return (scores+2*neighbor_scores)/3


def qwen_votes():
    jobs=read(choice.OUT/"jobs.json")
    receipt=full.ev.read_gzip(Path(__file__).with_name("qwen-choice-grades.json.gz"))
    votes=defaultdict(Counter)
    for shard in receipt["shards"]:
        assert shard["input_digest"]==study.digest(jobs)
        for i,values in shard["scores"]:
            r=jobs[i]
            winner=r["candidates"][values.index(max(values))]
            votes[r["uid"],r["file"]].update({t:int(winner==t) for t in r["counted"]})
    return votes


def register():
    votes=qwen_votes()
    info=read(study.WORK/"inputs.json")
    plans={}
    for c in study.cases():
        uid=c["post"]
        directory=Path(c["path"])
        p=read(directory/"plan.json")
        inventory=info[uid]
        ts=sorted(inventory["tests"])
        cap=math.ceil(len(ts)/4)
        matrix=DictVectorizer().fit_transform([features(study.describe(p,study.repo_for(c),t)) for t in ts])
        lexical=cosine_similarity(matrix)
        sides=[full.parent_reference(directory/d, read(directory/d/"pre.json"))[0] for d in ("initial","repeat")]
        parent=full.agree(*sides,"pre")[0]
        arms={"input_neighbors":{},"parent_neighbors":{},"parent_tiebreak":{}}
        for mid,file in inventory["selected"].items():
            q=np.array([votes[uid,file][t]/4 for t in ts])
            old=parent["mutants"][mid]["outcomes"]
            original=parent["original"]
            status=np.array(["?" if old.get(t) is None else "K" if old[t]!=original[t] else "S" for t in ts])
            # Similar tests share evidence most strongly if they produced
            # identical observations for both the original and the mutant.
            obs=np.array([old.get(t) or "?" for t in ts])
            ref=np.array([original[t] for t in ts])
            same_status=(status[:,None]==status)&(status!="?")
            same_observation=(obs[:,None]==obs)&(obs!="?")&(ref[:,None]==ref)
            behavioral=lexical*(1+same_status.astype(float)+2*same_observation)/4
            source=smooth(q,lexical.copy())
            localized=smooth(q,behavioral)
            for arm,score in (("input_neighbors",source),("parent_neighbors",localized),("parent_tiebreak",localized)):
                order=sorted(range(len(ts)),key=lambda i: (-(q[i] if arm=="parent_tiebreak" else 0),
                                                           -round(score[i],9),key("filter/"+ts[i])))
                arms[arm][mid]=[ts[i] for i in order[:cap]]
        plans[uid]=arms
    for arm in arms:
        assert sum(len(set(ts)) for row in plans.values() for ts in row[arm].values())==14038
    frozen(fusion.OUT/"schedules.json",plans)


if __name__=="__main__":
    fusion.OUT=full.WORK/"behavior-neighbors"
    fusion.OUT.mkdir(exist_ok=True)
    register()
    fusion.run()
    fusion.score(result_stem="qwen-behavior-neighbors")
