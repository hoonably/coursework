"""Chronological XGBoost on local static features available before mutant execution."""
import re
from selection import budget
from cohort import OPS


def features(row):
    st = row["structure"]
    lo,hi = st["method_lines"]
    changed = set(re.findall(r"\b[A-Za-z_]\w*\b",row["changed_context"]))
    return [row["distance"], hi-lo+1, row["line"]-lo, len(st["control_edges"]),
            len(st["prior_writes"]),len(st["preceding_calls"]),len(st["operand_names"]),
            len(changed.intersection(st["operand_names"])), int(bool(st["next_statement"])),
            *[int(row["original"]==op) for op in sorted(OPS)]]


def select(plan, earlier):
    from xgboost import XGBClassifier
    from time import monotonic
    start = monotonic()
    xx, yy = [], []
    for previous,truth in earlier:
        for row in previous["candidates"]:
            label = truth[row["id"]]["relevant"]
            if label is not None:
                xx.append(features(row))
                yy.append(int(label))
    rows = plan["candidates"]
    trained = len(set(yy))==2
    if trained:
        model = XGBClassifier(n_estimators=60,max_depth=3,learning_rate=0.08,n_jobs=1,random_state=42)
        model.fit(xx,yy)
        scores = model.predict_proba([features(r) for r in rows])[:,1]
    else:
        scores = [-r["distance"] for r in rows]
    order = sorted(zip(rows,scores,strict=True),key=lambda p:(-p[1],p[0]["distance"],p[0]["id"]))
    return {"selected":[r["id"] for r,v in order[:budget(len(rows))]],"trained":trained,
            "older_commits":[p["post"] for p,_ in earlier],"training_labels":len(yy),
            "seconds":monotonic()-start,"scores":{r["id"]:float(v) for r,v in order}}
