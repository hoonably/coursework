"""Rank API/CLI interface changes and shrink Qwen votes within parent execution families."""
import math
import re
from collections import Counter
from pathlib import Path

from behavior_neighbors import qwen_votes
from paired_review import full,fusion,study,read,frozen,key


def anchors(lines):
    # Extract external interface names from declarations and literal option
    # spellings. A change in surrounding documentation alone may be noisy;
    # a spelling appearing on both diff sides has no directional evidence.
    items=set()
    for s in lines:
        items.update(re.findall(r"(?<![\w-])(--[A-Za-z][\w-]*|-[A-Za-z])\b",s))
        items.update("--"+t for t in re.findall(r'\{\s*"([\w-]+)"\s*,\s*(?:no|required|optional)_argument',s))
        items.update(re.findall(r'\b(?:public|protected)\s+(?:[\w<>.,\[\] ]+\s+)?(\w+)\s*\(',s))
    return items


def test_tokens(desc):
    if "args" in desc:
        return {v.split("=")[0] for v in desc["args"]}
    return set(re.findall(r"\b(\w+)\s*\(",desc["excerpt"]))


def priors(p, mid, tests, parent):
    # Estimate test sensitivity from other mutations in the same source file,
    # weighting nearby sites more heavily. A pseudo-observation per class
    # keeps small/sparse parent profiles from becoming deterministic.
    m=next(x for x in p["candidates"] if x["id"]==mid)
    peers=[x for x in p["candidates"] if x["id"]!=mid and x["file"]==m["file"] and x["id"] in parent["mutants"]]
    peers.sort(key=lambda x:(x["function"]!=m["function"],abs(x["line"]-m["line"]),x["id"]))
    peers=peers[:max(1,math.ceil(math.sqrt(len(peers))))]
    scores=Counter()
    weights=Counter()
    for i,x in enumerate(peers):
        obs=parent["mutants"][x["id"]]["outcomes"]
        w=1/(1+i)**0.5
        for t in tests:
            if obs.get(t) is not None:
                scores[t]+=w*int(obs[t]!=parent["original"][t])
                weights[t]+=w
    return {t:(1+scores[t])/(2+weights[t]) for t in tests}


def prepare(votes=None):
    if votes is None:
        votes=qwen_votes()
    inventory=read(study.WORK/"inputs.json")
    plans={}
    for c in study.cases():
        uid=c["post"]; info=inventory[uid]; ts=info["tests"]; cap=math.ceil(len(ts)/4)
        base=Path(c["path"]); p=read(base/"plan.json")
        desc={t:study.describe(p,study.repo_for(c),t) for t in ts}
        tokens={t:test_tokens(d) for t,d in desc.items()}
        sides=[full.parent_reference(base/d,read(base/d/"pre.json"))[0] for d in ("initial","repeat")]
        parent=full.agree(*sides,"pre")[0]
        changed={}
        for diff in p["diffs"]:
            lines=diff["diff"].splitlines()
            plus=anchors(s[1:] for s in lines if s.startswith("+"))
            minus=anchors(s[1:] for s in lines if s.startswith("-"))
            changed[diff["file"]]=plus^minus
        arms={"interface_anchor":{},"interface_parent":{},"semantic_parent":{}}
        for mid,file in info["selected"].items():
            q=votes[uid,file]
            affinity=priors(p,mid,ts,parent)
            hit={t:bool(tokens[t]&changed[file]) for t in ts}
            for name in arms:
                # Retain the semantic vote tiers. Parent evidence is used as
                # a within-tier discriminator. A directly changed public name
                # contributes one vote (one of four repeated comparisons).
                use_interface=name!="semantic_parent"
                use_parent=name!="interface_anchor"
                order=sorted(ts,key=lambda t:(-q[t]-int(use_interface and hit[t]),
                    -affinity[t] if use_parent else 0,key("filter/"+t)))
                arms[name][mid]=order[:cap]
        plans[uid]=arms
    frozen(fusion.OUT/"schedules.json",plans)
    assert all(sum(len(set(ts)) for r in plans.values() for ts in r[a].values())==14038 for a in arms)


if __name__=="__main__":
    fusion.OUT=full.WORK/"interface-prior"
    fusion.OUT.mkdir(exist_ok=True)
    prepare()
    fusion.run()
    fusion.score(result_stem="qwen-interface-prior")
