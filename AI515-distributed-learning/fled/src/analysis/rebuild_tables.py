"""Generate manuscript rows from the paired removal audit and CPU measurements."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
data = ROOT / "results/removal"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path, help="Directory for generated LaTeX rows")
tables = parser.parse_args().output
tables.mkdir(parents=True, exist_ok=True)
fixed = json.loads((data / "fixed.json").read_text())

rules = ("Uniform", "Frozen", "Live")
matrix, multi = [
    json.loads((data / f"{name}.json").read_text()) for name in ("matrix", "multi")
]
panels = (
    ("main", "Main", 120, 3810),
    ("replication", "Repl.", 160, 5080),
    ("topics", "S64", 192, 192),
    ("mixed", "Mixed", 192, 192),
)
methods = ("FedAvg", "FedProx", "FedAvgM", "FedAdam", "Fed3R")
totals = [0] * 4
trials = {m: 0 for m in methods}
for panel, label, singles, cases in panels:
    for v in ("4B", "32B"):
        d = {m: matrix[f"{panel}/{v}/{m}"] for m in methods}
        for m in methods:
            key = f"{panel}/{v}/{m}"
            trials[m] += cases
            old = (v if panel == "topics" else panel) + "/" + m
            for i, r in enumerate(rules):
                a = d[m][r]
                if old in fixed and (panel == "topics" or v == "4B"):
                    for k in (
                        "pre",
                        "post",
                        "pairs",
                        "diff",
                        "single_changed",
                        "fixed_head_diff",
                    ):
                        assert abs(a[k] - fixed[old][r][k]) < 1e-12, (key, r, k)
                assert a["ordered_exact"] == a["single"] == singles
                assert a["single_changed"] == a["fixed_head_diff"] == singles * (i == 2)
                b = multi.get(key, {}).get(r)
                exact, changed, stale = (
                    (b["exact"], b["changed"], b["stale_exact"])
                    if b
                    else (a["ordered_exact"], a["single_changed"], a["stale_exact"])
                )
                assert (
                    exact == cases
                    and changed == cases * (i == 2)
                    and stale == cases * (i != 2)
                )
                totals[i] += stale
                if i == 2:
                    totals[3] += exact
            live = d[m]["Live"]
            assert live["pairs"] == singles * 112
            assert 0 < live["diff"] <= live["pairs"]
            for name in ("Uniform", "Frozen"):
                assert d[m][name]["diff"] == 0
n = sum(trials.values())
assert set(trials.values()) == {18548}
assert n == 92740 and totals == [n, n, 0, n]
expanded = data / "expanded"
ext = {v: json.loads((expanded / (v + ".json")).read_text())["models"] for v in ("4B","32B")}
for m in methods:
    for d in ext.values():
        a = d[m]
        assert len({a[k]["cases"] for k in rules}) == 1
        assert a["Live"]["cases"] == 96*254
        assert a["Live"]["stale_exact_single"] + a["Live"]["stale_exact_multi"] == 0
        trials[m] += a["Live"]["cases"]
n=sum(trials.values())
assert n == 336580 and set(trials.values()) == {67316}
(tables/"counts.tex").write_text(
    r"\newcommand{\perupdate}{" + f"{trials[methods[0]]:,}" + "}\n" +
    r"\newcommand{\perpolicy}{" + f"{n:,}" + "}\n")
pos=json.loads((expanded/"dissection.json").read_text())["position"]
lines=[]
for cohort in ("PolicyQA","external"):
    for model in ("4B","32B"):
        scores=pos[f"{cohort}/{model}"]["Fed3R"]
        lines.append(" & ".join([r"\multirow{2}{*}{" + ("PolicyQA" if cohort=="PolicyQA" else "S256") + "}" if model=="4B" else "",model]+[f"{scores[k]:.4f}" for k in ("prefix","move","design")])+r" \\")
(tables/"position-rows.tex").write_text("\n".join(lines)+"\n")
rows = []
for j, method in enumerate(methods):
    vals = []
    for v in ("4B", "32B"):
        for panel, _, _, _ in panels:
            live = matrix[f"{panel}/{v}/{method}"]["Live"]
            vals.append(f"{100 * live['diff'] / live['pairs']:.2f}")
        vals.append(f"{ext[v][method]['Live']['call_pct']:.2f}")
    rows.append(
        " & ".join(
            [
                r"\multirow{5}{*}{Live}" if not j else "",
                r"\multirow{5}{*}{Fixed log}" if not j else "",
                method,
                f"0/{trials[method]:,}",
                *vals,
            ]
        )
        + r" \\"
    )
# Exact head equality implies identical calls on the same committed prefixes.
rows.append(r"\midrule")
for policy, route, hits in (
    ("Live", "Replay", totals[3]),
    ("Frozen", "Design", totals[1]),
    ("Uniform", "Design", totals[0]),
):
    rows.append(r"\rowcolor{fled" + route + "}")
    rows.append(
        " & ".join(
            [
                r"\cellcolor{white}" + policy,
                "FLED-" + route,
                "Each of five",
                f"{n // len(methods):,}/{n // len(methods):,}",
                r"\multicolumn{10}{c}{0.00 in every setting}",
            ]
        )
        + r" \\"
    )
(tables / "paired-rows.tex").write_text("\n".join(rows) + "\n")

# Tables 1 and 4 use the existing draws on the frozen paper splits.
visibility=json.loads((data/"five/visibility.json").read_text())["PolicyQA/4B"]
rows=[]
for i,m in enumerate(methods):
    row=visibility[m]
    prefix=r"\multirow{5}{*}{Observed}" if i==0 else ""
    vals=[]
    for policy in ("uniform","frozen","live"):
        assert row["safe_"+policy]["missing"]==0
        assert row["observed_"+policy]["n"]==280
        vals.append(str(row["observed_"+policy]["missing"]))
    rows.append(" & ".join([prefix,m,*vals])+r" \\")
rows.extend([r"\midrule",r"Guaranteed & All five & 0 & 0 & 0 \\"])
(tables/"visibility-rows.tex").write_text("\n".join(rows)+"\n")

rows=[]
for v in ("4B","32B"):
    if rows:rows.append(r"\midrule")
    rows.append(r"\multicolumn{6}{c}{Qwen3-"+v+r"} \\")
    rows.append(r"\cmidrule(lr){1-6}")
    rows.append(r"Update & Main & Repl. & S64 & Mixed & S256 \\")
    rows.append(r"\midrule")
    values=[[matrix[f"{panel}/{v}/{m}"]["Frozen"]["pre"] for panel,*_ in panels]+[ext[v][m]["Frozen"]["tpc"]] for m in methods]
    maxima=list(map(max,zip(*values)))
    for m,vals in zip(methods,values):
        cells=[r"\textbf{"+f"{x:.4f}"+"}" if x==best else f"{x:.4f}" for x,best in zip(vals,maxima)]
        rows.append(" & ".join([m,*cells])+r" \\")
(tables/"solver-rows.tex").write_text("\n".join(rows)+"\n")

# Table 2. Each optimizer sees the same 560 single departures. Store packet
# sizes together only when the measurements agree across optimizers.
routes = json.loads((data / "all_routes.json").read_text())
assert set(routes) == set(methods)
for m in methods:
    for model, expected in (("4B", 280), ("32B", 280), ("all", 560)):
        part = routes[m][model]
        for name, s in part.items():
            assert s["n"] == expected
            if name == "simple":
                assert 0 <= s["complete"] <= expected
                continue
            assert s["pairs"] == 112 * expected and s["ms"] > 0
            if name not in ("stale", "observed"):
                assert s["exact"] == expected and s["diff"] == 0
        assert part["observed"]["mb"] == part["design"]["mb"] == part["stale"]["mb"]
        if model != "all":
            assert part["stale"]["diff"] == sum(
                matrix[f"{p}/{model}/{m}"]["Live"]["diff"]
                for p in ("main", "replication")
            )
# Validate the decomposition of the 280 Frozen FedAvg failures in Sec. 5.2.
visibility = json.loads((ROOT / "results/observed/matched.json").read_text())["report"]
observed = [
    visibility[c + "/FedAvg"]["observed_frozen"] for c in ("main", "replication")
]
missing = sum(r["missing"] for r in observed)
changed = sum(r["changed"] for r in observed)
assert routes["FedAvg"]["4B"]["observed"]["exact"] == 0
assert (missing, changed - missing, 280 - changed) == (245, 24, 11)
assert sum(routes[m]["all"]["simple"]["complete"] for m in methods) == 4
assert sum(routes[m]["all"]["simple"]["missing"] for m in methods) == 24301
for m in methods:
    arm = routes[m]["all"]
    assert arm["observed"]["exact"] == arm["stale"]["exact"] == 0
    assert arm["compact"]["ms"] < arm["full"]["ms"]
    assert round(100 * (1 - arm["compact"]["mb"] / arm["full"]["mb"]), 1) == 67.4
controls = json.loads((data / "controls.json").read_text())
prior = json.loads((data / "prior.json").read_text())
rows = []
for key, label in (
    ("frozen_ref", "Retrain"),
    ("observed", "Observed + fixed log"),
    ("prefix", "First four"),
    ("design", r"\textbf{FLED-Design}"),
    ("live_ref", "Retrain"),
    ("stale", "Fixed log"),
    ("full", "Full replay"),
    ("loose", "Quota $n$"),
    ("compact", r"\textbf{FLED-Replay}"),
):
    if key in ("prefix", "loose", "full", "compact"):
        # control_job asserts equality on every departure before emitting any row.
        cells = [
            dict(**controls[m][key], n=controls[m]["n"], exact=controls[m]["n"])
            for m in methods
        ]
    else:
        cells = [routes[m]["all"][key] for m in methods]
    total = sum(s["n"] for s in cells)
    hits = sum(s["exact"] for s in cells)
    assert total == 2800
    exact = "Ref." if key.endswith("_ref") else f"{hits:,}/{total:,}"
    if "mb" in cells[0]:
        assert len({s["mb"] for s in cells[:-1]}) == 1
        sizes = [f"{s['mb']:.3f}" for s in (cells[0], cells[-1])]
    else:
        sizes = ["--", "--"]
    if key == "live_ref":
        rows.append(r"\midrule")
    if key in ("design", "compact"):
        rows.append(
            r"\rowcolor{fledDesign}" if key == "design" else r"\rowcolor{fledReplay}"
        )
        exact = r"\textbf{" + exact + "}"
    policy = {
        "frozen_ref": r"\multirow{4}{*}{Frozen}",
        "live_ref": r"\multirow{5}{*}{Live}",
        "design": r"\cellcolor{white}",
        "compact": r"\cellcolor{white}",
    }.get(key, "")
    rows.append(
        " & ".join([policy, label, exact, *sizes, *[f"{s['ms']:.2f}" for s in cells]])
        + r" \\"
    )
(tables / "routes-rows.tex").write_text("\n".join(rows) + "\n")

questions = json.loads((data / "questions.json").read_text())
rows = []
for c, label in (("main", "Main"), ("replication", "Replication")):
    for algo in ("Fed3R", "FedAvg"):
        live = fixed[c + "/" + algo]["Live"]
        cell = questions[c]["cross"][algo]
        assert (live["diff"], live["pairs"]) == (cell[algo], cell["pairs"])
        for rule, metrics in questions[c]["pool"][algo].items():
            vals = [f"{metrics[k]:.4f}" for k in ("full", "observed", "safe")]
            vals += [f"{metrics[k]:+.2f}" for k in ("delta", "low", "high")]
            rows.append(" & ".join([label, algo, rule.title(), *vals]) + r" \\")
    if c == "main":
        rows.append(r"\midrule")
(tables / "pool-rows.tex").write_text("\n".join(rows) + "\n")

clients = json.loads((data / "clients.json").read_text())
grid = json.loads((data / "grid.json").read_text())
local_rows = []
for c, label in (("main", "Main"), ("replication", "Replication")):
    for rule in rules:
        v = clients[c][rule]
        for algo in ("Fed3R", "FedAvg"):
            assert abs(v[algo] - fixed[c + "/" + algo][rule]["pre"]) < 1e-12
        local_rows.append(
            " & ".join(
                [r"\multirow{3}{*}{" + label + "}" if rule == rules[0] else "", rule,
                 r"\multirow{3}{*}{" + f"{clients[c]['Unadapted']:.4f}" + "}" if rule == rules[0] else ""]
                + [
                    f"{v[k]:.4f}"
                    for k in ("Local ridge", "Fed3R", "Local GD", "FedAvg")
                ]
            )
            + r" \\"
        )
    if c == "main":
        local_rows.append(r"\midrule")
(tables / "local-rows.tex").write_text("\n".join(local_rows) + "\n")
grid_rows = []
for a, b in zip(grid["main"], grid["replication"], strict=True):
    assert (a["lr"], a["steps"]) == (b["lr"], b["steps"])
    vals = [r"\multirow{3}{*}{" + f"{a['lr']:.2f}" + "}" if a["steps"] == 1 else "", str(a["steps"])]
    if a["steps"] == 1 and a["lr"] != 0.02:
        grid_rows.append(r"\midrule")
    for c, v in (("main", a), ("replication", b)):
        if v["lr"] == 0.04 and v["steps"] == 5:
            for rule in rules:
                assert abs(v[rule] - clients[c][rule]["FedAvg"]) < 1e-12
            assert v["mismatch"] == fixed[c + "/FedAvg"]["Live"]["diff"]
        vals.extend(f"{v[rule]:.4f}" for rule in rules)
        vals.append(f"{100 * v['mismatch'] / v['pairs']:.2f}")
    grid_rows.append(" & ".join(vals) + r" \\")
(tables / "grid-rows.tex").write_text("\n".join(grid_rows) + "\n")

groups = json.loads((data / "groups.json").read_text())
rows = []
for name in rules:
    d = groups[name]
    v = d["per_1000_calls"]
    assert list(v) == ["M1", "M2", "M3", "M4", "M5", "R1", "R2"]
    rows.append(
        " & ".join(
            [
                name,
                *(f"${x:+.2f}$" for x in v.values()),
                f"{d['mean']:.2f}",
                f"{d['sd']:.2f}",
            ]
        )
        + r" \\"
    )
(tables / "group-rows.tex").write_text("\n".join(rows) + "\n")

wide = json.loads((data / "wide.json").read_text())
rows = []
for name in rules:
    for d in (0, 7):
        item = wide["totals"][f"{name}/{d}"]
        assert (item["n"], item["heldout_n"]) == (3136, 784)
        vals = [name if d == 0 else "", "First" if d == 0 else "Last"]
        vals.extend(f"{item[k]}/7" for k in ("exact_fixed", "exact_regenerated"))
        vals.extend(
            str(item[k])
            for k in ("output_diff", "same_output_feature_diff", "heldout_call_diff")
        )
        vals.append(f"{item['calls_fixed'] - item['calls_fresh']:+d}")
        rows.append(" & ".join(vals) + r" \\")
(tables / "wide-rows.tex").write_text("\n".join(rows) + "\n")

study = json.loads((data / "frozen_fit.json").read_text())["summary"]
rows = []
for stage in ("5", "25", "100", "500", "2500", "limit", "Fed3R"):
    cols = [
        {"limit": "Fixed point", "Fed3R": "Fed3R", "2500": "2,500"}.get(stage, stage)
    ]
    for cohort in ("main", "replication"):
        v = study[cohort][stage]
        if stage in ("5", "Fed3R"):
            method = "FedAvg" if stage == "5" else "Fed3R"
            assert abs(v["tpc"] - clients[cohort]["Frozen"][method]) < 1e-12
        cols.extend(
            [f"{100 * v['gap']:.2f}", f"{v['tpc']:.4f}"]
        )
    rows.append(" & ".join(cols) + r" \\")
(tables / "frozen-fit-rows.tex").write_text("\n".join(rows) + "\n")

# Distinct references: FedAvg and stochastic FATS. No cross-block ranking.
prior_rows = []
for tag, label in [
    ("eraser_2_2", "FedEraser (2, 2)"),
    ("eraser_2_3", "FedEraser (2, 3)"),
    ("eraser_1_5", "FedEraser (1, 5)"),
    ("eraser_1_5_refresh", r"\quad + recollection"),
    ("fixed", "FedAvg, fixed logs"),
    ("fedavg_fled", r"\textbf{FedAvg + FLED}"),
    ("fats_8_fixed", "FATS-CU, fixed logs"),
    ("fats_8_compact", r"\quad + \textbf{FLED-Replay}"),
]:
    if tag == "fats_8_fixed":
        prior_rows.append(r"\midrule")
    if tag in ("fedavg_fled", "fats_8_compact"):
        prior_rows.append(r"\rowcolor{fledReplay}")
    cells = [label]
    for policy in ("frozen", "live"):
        if policy == "frozen" and tag.endswith("compact"):
            cells.extend(["--", "--"])
            continue
        if tag == "fedavg_fled":
            # FedEraser uses permutations of eligible positions. On Frozen,
            # replay of that same ledger is precisely the Design operation.
            route = (
                prior["frozen"]["fixed"]
                if policy == "frozen"
                else routes["FedAvg"]["all"]["compact"]
            )
            assert route["exact"] == 560 and route["diff"] == 0
            cells.extend(["0.00", "0.00"])
            continue
        d = prior[policy][tag]
        assert d["n"] == 560
        cells.extend(
            [
                f"{100 * d['median_error']:.2f}",
                f"{100 * d['diff'] / (112 * d['n']):.2f}",
            ]
        )
    prior_rows.append(" & ".join(cells) + r" \\")
(tables / "prior-rows.tex").write_text("\n".join(prior_rows) + "\n")

# Table 2, lower panel. The same 16 draw seeds and quotas are used for
# observed and guaranteed proposals. The default draws in Table 4 differ.
utility_rows=[]
paired_pools=json.loads((data/"five/pools.json").read_text())
for method in methods:
    cells=[method]
    for setting in ("main/4B","replication/4B","external/4B","external/32B"):
        row=paired_pools[setting][method]
        cells.extend([f"{row['observed']:.5f}",r"\cellcolor{fledDesign}"+f"{row['safe']:.5f}"])
    utility_rows.append(r"\multicolumn{2}{l}{"+cells[0]+"} & "+" & ".join(cells[1:])+r" \\")
(tables/"utility-rows.tex").write_text("\n".join(utility_rows)+"\n")

budget = json.loads((expanded / "budget.json").read_text())
rows = []
for frac in (0.0625, 0.125, 0.25, 0.5, 0.75, 1.0):
    row = [f"{100*frac:g}"]
    for v in ("4B", "32B"):
        if frac == 0.25:
            d = ext[v]["Fed3R"]
            mb, tpc, diff = d["compact_control"]["mb"], d["Live"]["tpc"], d["Live"]["call_pct"]
        else:
            d = budget[v][str(frac)]
            assert d["tests"] == 768 and d["pairs"] == 86016
            assert d["changed"] == (768 if frac < 1 else 0)
            assert d["tol_match"] == (0 if frac < 1 else 768)
            mb, tpc, diff = d["mb"], d["live"], 100*d["mismatch"]/d["pairs"]
        row.extend([f"{mb:.2f}", f"{tpc:.4f}", f"{diff:.2f}"])
    if frac == .25:
        rows.append(r"\rowcolor{fledReplay}")
    rows.append(" & ".join(row)+r" \\")
(tables / "budget-rows.tex").write_text("\n".join(rows)+"\n")
