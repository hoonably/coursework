"""Score the frozen robustness comparisons and package actual GPU and native receipts."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import median
import tarfile
from tempfile import TemporaryDirectory

from experiment import (ARCHIVE, HERE, WORK, MODES, LAYOUTS, PROJECTS, budget, digest, extract, folders,
                        hybrid, inputs, load, ranking, render, save, sha, signature)
from consensus import verified_reference
from evaluation import labels
from publish import score_filters

OUTPUT = HERE / "results/selection-robustness"


def write_csv(file, rows):
    with file.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def comparison(a, b):
    return Counter(win=int(a>b), tie=int(a==b), loss=int(a<b))


def score(root, run):
    selections, overlaps, measured, inference = [], [], [], []
    for case in folders():
        src, new = root/case, run/case
        plan, pre, ids, groups, rule, sources, canon = inputs(src)
        post = load(src/"post.json")
        before, after, *_ = verified_reference(src, plan, pre, post)
        truth = labels(before, after)
        if truth != load(src/"evaluation.json")["labels"]:
            raise ValueError("Reference does not match the published labels")
        positive = {m for m,v in truth.items() if v["relevant"] is True}
        unknown = {m for m,v in truth.items() if v["relevant"] is None}
        sites = {r["id"]:(r["file"],r["line"]) for r in plan["candidates"]}
        k = budget(len(ids))
        identity = {"project": plan["project"], "case":plan["case"], "post":plan["post"]}
        previous = load(src/"online.json")["previous"][-3:]
        if any(int(h["date"]) >= int(plan["date"]) for h in previous):
            raise ValueError("Noncausal prior feedback")
        for prompt in sources["rolling_groups"]["prompts"]["rolling_groups"]:
            if json.loads(prompt).get("previous_commit_feedback", []) != previous:
                raise ValueError("Archived feedback changed")
        gpu = load(new/"gpu.json")
        native = load(new/"native.json")
        if gpu["post"] != plan["post"] or native["post"] != plan["post"]:
            raise ValueError("Receipt is for another commit")
        canonical_sets = {}
        test_sets = {}
        for layout in LAYOUTS:
            orders = {}
            for mode in MODES:
                if layout == "ascending":
                    orders[mode] = canon[mode]
                    cost = sources[mode]["cost"][mode]
                else:
                    receipt = gpu["layouts"][layout][mode]
                    prompts = [render(p, layout) for p in sources[mode]["prompts"][mode]]
                    if digest(json.dumps(prompts, ensure_ascii=False).encode()) != receipt["prompt_sha256"]:
                        raise ValueError("Cannot reproduce measured prompts")
                    orders[mode] = ranking(ids, receipt["margins"], None if mode=="no_history" else groups)
                    if orders[mode][:k] != receipt["selected"]:
                        raise ValueError("Selection differs from measured margins")
                    cost = receipt["cost"]
                inference.append({**identity, "layout":layout, "mode":mode,
                                  "reused":layout=="ascending", "candidates":len(ids), **cost})
            chosen = {name:order[:k] for name,order in orders.items()}
            chosen.update(parent_kill_count=rule[:k], hybrid=hybrid(rule,orders["rolling_groups"],k),
                          hybrid_no_history=hybrid(rule,orders["no_history"],k))
            for method, chosen_ids in chosen.items():
                chosen_set = set(chosen_ids)
                if len(chosen_ids)!=k or len(chosen_set)!=k or not chosen_set<=set(ids):
                    raise ValueError("Invalid budget")
                if layout == "ascending":
                    canonical_sets[method] = chosen_set
                    test_sets[method] = chosen_ids
                hits = positive & chosen_set
                selections.append({**identity, "layout":layout, "method":method, "selected":k, "hits":len(hits),
                                   "unknown_selected":len(unknown & chosen_set), "positive_sites":len({sites[m] for m in hits}),
                                   "overlap_canonical":len(chosen_set & canonical_sets[method])})
            model, parent = set(chosen["rolling_groups"]), set(rule[:k])
            anchors = set(rule[:(k+1)//2])
            open_slots = k-len(anchors)
            rest = set(ids)-anchors
            random_hits = len(positive & anchors)
            if open_slots:
                random_hits += open_slots*len(rest&positive)/len(rest)
            overlaps.append({**identity, "layout":layout, "budget":k, "common_candidates":len(model&parent),
                             "common_hits":len(model&parent&positive), "model_only_hits":len((model-parent)&positive),
                             "rule_only_hits":len((parent-model)&positive), "union_hits":len((parent|model)&positive),
                             "random_fill_expected":random_hits})
        frozen = load(new/"selections.json")
        if frozen["post"]!=plan["post"] or frozen["selected"]!={m:test_sets[m] for m in ("hybrid","parent_kill_count")}:
            raise ValueError("Frozen native input differs from independent reconstruction")
        original_run = load(src/"controls.json")["runs"]["run_all"]
        eligible = {t for t,v in pre["original"].items() if v is not None}
        for method, receipt in {**native["runs"], "rolling_groups":original_run}.items():
            selected = set(test_sets[method])
            if (set(receipt["mutants"])!=selected or set(receipt["tests"])!=selected or
                    any(set(t)!=eligible for t in receipt["tests"].values())):
                raise ValueError("Native execution used different candidates or tests")
            stats = score_filters(before, after, receipt)
            if stats["relevant_selected"]!=len(selected&positive):
                raise ValueError("Witness/label mismatch")
            measured.append({**identity, "method":method,"reused":method=="rolling_groups", **stats,
                             "setup_seconds":receipt["setup_seconds"], "native_seconds":receipt["wall_seconds"],
                             "build_seconds":sum(r["build_seconds"] for r in receipt["mutants"].values()),
                             "test_seconds":sum(r["test_seconds"] for r in receipt["mutants"].values()),
                             "error_mutants":sum("error" in r for r in receipt["mutants"].values())})
    return selections, overlaps, measured, inference


def summary(selections, overlaps, measured, inference):
    result = {}
    for proj in PROJECTS:
        per_layout = {}
        for layout in LAYOUTS:
            subset = [r for r in selections if r["project"]==proj and r["layout"]==layout]
            groups = defaultdict(dict)
            for r in subset:
                groups[r["method"]][r["case"]]=r
            comparison_rows = {}
            for m,rows in groups.items():
                pairs=Counter()
                for case,r in rows.items():
                    pairs.update(comparison(r["hits"],groups["parent_kill_count"][case]["hits"]))
                comparison_rows[m] = {"hits":sum(r["hits"] for r in rows.values()),
                                      "unknown_selected":sum(r["unknown_selected"] for r in rows.values()),
                                      "positive_sites":sum(r["positive_sites"] for r in rows.values()),
                                      "canonical_selected_retained":sum(r["overlap_canonical"] for r in rows.values()),
                                      "commits_with_changed_selection":sum(r["overlap_canonical"]<r["selected"] for r in rows.values()),
                                      "vs_parent_rule":dict(pairs)}
            ov = [r for r in overlaps if r["project"]==proj and r["layout"]==layout]
            per_layout[layout] = {"methods":comparison_rows, "commits":len(ov),
                                  **{m:sum(r[m] for r in ov) for m in ("common_candidates","common_hits","model_only_hits",
                                                                       "rule_only_hits","union_hits","random_fill_expected","budget")}}
        native = {}
        for m in ("parent_kill_count","rolling_groups","hybrid"):
            rows=[r for r in measured if r["project"]==proj and r["method"]==m]
            native[m]={x:sum(r[x] for r in rows) for x in ("scheduled","returned","relevant_selected","relevant_observed",
                                                           "rerun_disagreements","error_mutants")}
            native[m]["median_native_seconds"]=median(r["native_seconds"] for r in rows)
        new=[r for r in inference if r["project"]==proj and not r["reused"]]
        result[proj]={"layouts":per_layout, "native":native, "new_input_tokens":sum(r["input_tokens"] for r in new),
                      "new_candidate_scores":sum(r["candidates"] for r in new),
                      "new_inference_worker_seconds":sum(r["seconds"] for r in new)}
    return result


def markdown(stats, wall):
    names = {"coreutils-18":"Coreutils","commons-csv-16":"Commons CSV"}
    order = {"ascending":"기준","descending":"역순","hashed":"고정 해시 순서"}
    lines = ["# 부모 실행 이력과 모델 선택의 보완성", "",
             "기존 34개 커밋에서 후보·선택 예산·정답표를 고정했다. 각 열은 관련성이 두 번 확인된 mutant의 적중 합계다."]
    for p,s in stats.items():
        counts=[v["methods"] for v in s["layouts"].values()]
        wins=sum(m["rolling_groups"]["hits"]>m["parent_kill_count"]["hits"] for m in counts)
        combined=sum(m["hybrid"]["hits"]>m["parent_kill_count"]["hits"] for m in counts)
        lines += ["", f"{names[p]}에서 부모 규칙을 앞선 입력 순서는 그룹 + 피드백 {wins}/3개, 혼합 {combined}/3개였다."]
    lines += ["", "두 프로젝트 모두에서 그룹 + 피드백과 혼합 방식은 사전에 정한 ‘세 순서 모두에서 부모 규칙보다 높은 적중’ 기준을 충족하지 못했다."
              if not any(all(v["methods"][m]["hits"]>v["methods"]["parent_kill_count"]["hits"] for v in s["layouts"].values())
                         for s in stats.values() for m in ("rolling_groups","hybrid"))
              else "세 순서에서의 규칙 대비 적중 수를 아래에 함께 표시했다.","",
             "| 프로젝트 | 필드 순서 | 부모 kill 수 | 이력 없는 모델 | 이력 그룹 | 그룹 + 피드백 | 절반 규칙 + 모델 | 절반 규칙 + 이력 없는 모델 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for p,s in stats.items():
        for key,x in s["layouts"].items():
            m=x["methods"]
            cols=[names[p],order[key],*[str(m[a]["hits"]) for a in ("parent_kill_count","no_history","grouped_history",
                                                                    "rolling_groups","hybrid","hybrid_no_history")]]
            lines.append("| "+" | ".join(cols)+" |")
    lines += ["","## 서로 다른 후보를 찾았는가","","기준 순서에서 부모 규칙과 그룹 + 피드백의 교집합을 계산했다. "
              "무작위 대조는 규칙으로 절반을 고른 뒤 남은 자리만 균등 추출했을 때의 정확한 기대값이다.","",
              "| 프로젝트 | 선택 예산 | 같은 후보 | 둘 다 적중 | 모델만 | 규칙만 | 무작위로 나머지를 채운 기대 적중 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for p,s in stats.items():
        x=s["layouts"]["ascending"]
        lines.append(f"| {names[p]} | {x['budget']} | {x['common_candidates']} | {x['common_hits']} | "
                     f"{x['model_only_hits']} | {x['rule_only_hits']} | {x['random_fill_expected']:.2f} |")
    lines += ["","## 입력 순서가 결과에 미친 영향","",
              "시스템 지시와 JSON 값·리스트 순서는 고정했다. 과거 피드백은 최초 정책이 당시 실제로 얻은 관측을 사용했다. "
              "아래는 그룹 + 피드백과 부모 규칙을 각 커밋의 같은 예산에서 비교한 결과다.","",
              "| 프로젝트 | 순서 | 규칙 대비 승 / 무 / 패 | 기준 순서와 같은 후보 / 예산 | 선택이 달라진 커밋 |",
              "|---|---|---:|---:|---:|"]
    for p,s in stats.items():
        for key,x in s["layouts"].items():
            r=x["methods"]["rolling_groups"];d=r["vs_parent_rule"]
            lines.append(f"| {names[p]} | {order[key]} | {d['win']} / {d['tie']} / {d['loss']} | "
                         f"{r['canonical_selected_retained']} / {x['budget']} | {r['commits_with_changed_selection']} / {x['commits']} |")
    lines += ["","## 전체 테스트 실제 실행","",
              "두 신규 정책은 원본과 선택한 mutant를 다시 빌드·실행했다. 순수 모델은 이전 실험의 동일 후보 전체 테스트 실행을 재사용했다. "
              "시간은 커밋당 현재 버전 빌드·전체 테스트 중앙값이며 추론 비용은 별도다. 실행 시점과 동시 부하는 다를 수 있다.","",
              "| 프로젝트 | 선택 방법 | 실행 테스트 쌍 | 재현 / 선택된 양성 | 현재 버전 실행 |",
              "|---|---|---:|---:|---:|"]
    for p,s in stats.items():
        for m,label in (("parent_kill_count","부모 규칙"),("rolling_groups","그룹 + 피드백"),("hybrid","절반 규칙 + 모델")):
            n=s["native"][m]
            lines.append(f"| {names[p]} | {label} | {n['scheduled']:,} | {n['relevant_observed']} / {n['relevant_selected']} | {n['median_native_seconds']:.1f}초 |")
    tokens=sum(s["new_input_tokens"] for s in stats.values())
    scores=sum(s["new_candidate_scores"] for s in stats.values())
    lines += ["", f"새 Qwen3-8B 점수 {scores:,}개, 입력 {tokens:,}토큰. 새 GPU 추론과 전체 테스트 병렬 작업의 실측 경과 시간 {wall/60:.1f}분. "
              "기준 순서의 점수와 두 번 확인한 정답표는 기존 실측을 재사용했다. 동일 코호트를 사용한 후속 실험이며 Java의 확인된 양성은 두 개다.","",
              "[실험 설계와 재실행 방법](../../robustness/README.md) · [커밋별 선택](selection.csv) · [후보 겹침](overlap.csv) · "
              "[실제 빌드·테스트](native.csv) · [GPU 시간·토큰](inference.csv) · [원본 측정 기록](measurements.tar.gz)"]
    return "\n".join(lines)+"\n"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUTPUT)
    args=parser.parse_args()
    dest=args.output.resolve()
    if dest.exists():
        parser.error(f"Destination exists: {dest}")
    dest.parent.mkdir(exist_ok=True,parents=True)
    run=WORK/signature()
    with TemporaryDirectory() as tmp, TemporaryDirectory(dir=dest.parent) as stage:
        root=Path(tmp);extract(root)
        s,o,n,i=score(root,run)
        if (len(s),len(o),len(n),len(i))!=(34*3*6,34*3,34*3,34*3*3):
            raise ValueError("Incomplete experiment")
        folder=Path(stage)/"export";folder.mkdir()
        for name,rows in (("selection",s),("overlap",o),("native",n),("inference",i)):
            write_csv(folder/(name+".csv"),rows)
        stats=summary(s,o,n,i)
        attempts=[load(f) for f in sorted((run/"attempts").glob("*.json"))]
        if not attempts or attempts[-1]["failures"]:
            raise ValueError("Missing successful experiment receipt")
        with tarfile.open(folder/"measurements.tar.gz","w:gz",compresslevel=5) as tar:
            for f in sorted(run.rglob("*.json")):
                tar.add(f,arcname=str(f.relative_to(run)),recursive=False)
        wall=sum(a["wall_seconds"] for a in attempts if a["new_jobs"])
        manifest={"source_evidence_sha256":load(ARCHIVE/"provenance.json")["evidence_sha256"],
                  "evidence_sha256":sha(folder/"measurements.tar.gz"),"execution_signature":signature(),
                  "report_sha256":sha(Path(__file__)),"experiment_sha256":sha(Path(__file__).with_name("experiment.py")),
                  "protocol_sha256":sha(Path(__file__).with_name("README.md")),"attempts":attempts,"projects":stats}
        save(folder/"summary.json",manifest)
        (folder/"README.md").write_text(markdown(stats,wall))
        folder.rename(dest)
    print(dest)


if __name__=="__main__":
    main()
