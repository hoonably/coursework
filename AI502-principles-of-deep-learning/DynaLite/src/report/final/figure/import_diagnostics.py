"""Aggregate the paired RoboCasa diagnostics, one observation per task and layout."""
from pathlib import Path
import json
import sys
import numpy as np

data = Path(__file__).resolve().parents[4] / "results/figure-data"
rows = [json.loads(p.read_text()) for p in sorted(Path(sys.argv[1]).glob("*.json"))]
assert len(rows) == len({(r["source"]["task"], r["source"]["episode"]//10) for r in rows}) == 50
assert len({r["source"]["task"] for r in rows}) == 10
assert all(abs(r["score"]-r["source"]["official_scores"][0]) < 1e-6 for r in rows)
def stats(a):
    assert np.isfinite(a).all()
    return dict(zip(("q25","median","q75"),np.percentile(a,[25,50,75],axis=0).tolist()))

edm = dict(protocol=dict(scenes=50,trace_nfe=100,extended_sigma_min=.02,
    error_reference_nfe=50,native_sigma_min=4.,draws="One draw per stage per held-out observation"))
for key in ("cos","ratio","variation_rms","error"):
    panel = edm[key] = {"stages":{}}
    for stage in ("Action","Future","Value"):
        values = []
        for r in rows:
            d = r["stages"][stage]
            assert len(d["trace"]) == 100 and d["fine_nfe"] == 50
            if key == "error":
                x,y = d["coarse_nfe"],d["error"]
            else:
                field = "interval_sigma" if key=="variation_rms" else "sigma"
                x,y = map(list,zip(*[(z[field],z[key]) for z in d["trace"] if key in z]))
            assert panel.setdefault("x",x)==x
            values.append(y)
        panel["stages"][stage] = stats(values)
sigma = sorted({z["sigma"] for z in rows[0]["gains"]},reverse=True)
assert len(sigma)==5
gains = {}
for block in ("AA","FF","VV","AF","AV","FV"):
    values = []
    for r in rows:
        scene = []
        for s in sigma:
            z = [p for p in r["gains"] if p["block"]==block and p["sigma"]==s]
            assert sorted(p["fraction"] for p in z)==[1/128,1/64,1/32]
            assert all(p["repeat_rms"]==0 and p["direction"]=="rademacher" for p in z)
            scene.append(float(np.median([p["gain_rms"] for p in z])))
        values.append(scene)
    gains[block]=np.array(values)
order=(gains["AF"]>gains["AV"]) & (gains["AV"]>gains["FV"])
cross=dict(sigma=sigma,ordered=order.sum(axis=0).tolist(),blocks={k:stats(v) for k,v in gains.items()},
    observations=[{k:r["source"][k] for k in ("task","episode","decision")} for r in rows])
print(cross["ordered"],{k:v["median"][:2] for k,v in edm["error"]["stages"].items()})
for file,obj in [("robocasa_edm",edm),("conditioning50",cross)]:
    (data/(file+".json")).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
