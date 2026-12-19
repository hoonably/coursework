"""Publish matched 50-commit proposal pipeline results from completed case receipts."""
from statistics import median
import argparse
import json

from cohort_data import read, save
from display_names import SOL_LOW
from run_proposal_50 import MODELS, OUTPUT, ROOT, CAP, add_usage

MODEL_NAMES = {"qwen8":"Qwen3-8B","sol":SOL_LOW}
RANK_NAMES = {"distance":"변경 줄 거리","parent_kill_count":"부모 kill count",
              "code":"코드만","raw":"부모 관측 직접 제공","grouped":"부모 관측 그룹화",
              "rolling":"그룹화 + 이전 실행 피드백"}
FILTER_NAMES = {"run_all":"전체 재실행","kill_reach":"부모 kill/reach 우선",
                "filter_no_history":"LLM · 실행 이력 없음","full_pipeline":"LLM · 실행 이력 + 피드백",
                "plain_pipeline":"LLM · 이력 없는 전체 경로"}


def summary(stage,rows):
    return {k:sum(r.get(k,0) for r in rows) for k in stage}


def restore_usage(row, receipts):
    # Earlier runs saved aggregates from a one-shot iterator. Reconstruct them
    # from model receipts so reporting can reuse the native execution unchanged.
    def recover(result, folder):
        usage = result.get("usage", {})
        if usage.get("output_tokens") and usage.get("calls"):
            return
        paths = sorted(folder.glob("*.json"))
        if not paths:
            raise ValueError(f"No model receipts in {folder}")
        totals = add_usage(read(path)["usage"] for path in paths)
        if usage.get("input_tokens") != totals["input_tokens"]:
            raise ValueError(f"Model receipt input-token total differs in {folder}")
        result["usage"] = totals

    for mode in ("code", "raw", "grouped", "rolling"):
        actual = "grouped" if mode == "rolling" and not row["previous"] else mode
        recover(row["ranks"][mode], receipts / "rank" / actual)
    for name, mode in (("full_pipeline", "rolling"), ("filter_no_history", "fixed-code"),
                       ("plain_pipeline", "pipeline-code")):
        recover(row["filter_costs"][name], receipts / "filter" / mode)


def load_completed(*, recover_usage=False):
    spec=read(ROOT/"protocol.json")
    by_model={}
    status={}
    for model in MODELS:
        rows=[]
        status[model]={}
        for c in spec["cases"]:
            file=ROOT/model/c["project"]/"completed"/f"{c['post']}.json"
            if file.is_file():
                row=read(file)
                if (row["post"],row["candidates"])!=(c["post"],c["candidates"]):
                    raise ValueError("Receipt differs from the locked cohort")
                if any(h["date"]>=c["date"] for h in row["previous"]):
                    raise ValueError("Future test information in feedback")
                if any(len(r["positive_ranks"])!=c["positives"] for r in row["ranks"].values()):
                    raise ValueError("Frozen positives differ")
                if recover_usage:
                    restore_usage(row, ROOT / model / c["project"] / "receipts" / c["post"])
                rows.append(row)
            state=status[model].setdefault(c["project"],dict(complete=0,expected=0))
            state["expected"]+=1
            state["complete"]+=int(file.is_file())
        by_model[model]=rows
    return spec,by_model,status


def aggregate(rows):
    ranks={}
    for key in RANK_NAMES:
        receipts=[r["ranks"][key] for r in rows]
        ranks[key]=dict(
            hits={str(k):sum(i<=k for r in receipts for i in r["positive_ranks"]) for k in (5,10,20,50)},
            positives=sum(len(r["positive_ranks"]) for r in receipts),
            candidates_reviewed=sum(min(r["candidates"],CAP) for r in rows),
            confirmed_unknown_selected=sum(r["unknown_top20"] for r in receipts),
            usage=summary(("input_tokens","output_tokens","calls"),[r.get("usage",{}) for r in receipts]),
            inference_wall_seconds=sum(r.get("wall_seconds",0) for r in receipts))
    fields=("scheduled","possible","returned","known_skipped","bad_reuse","relevant_selected",
            "relevant_observed","rerun_comparable","rerun_disagreements","skipped")
    reruns={}
    for key in FILTER_NAMES:
        receipts=[r["reruns"][key] for r in rows]
        decisions=[r.get("filter_costs",{}).get(key,{}) for r in rows]
        reruns[key]=dict(**summary(fields,receipts),
            wall_seconds=sum(r["wall_seconds"] for r in receipts),
            median_wall_seconds=median(r["wall_seconds"] for r in receipts),
            filter_wall_seconds=sum(r.get("wall_seconds",0) for r in decisions),
            filter_usage=summary(("input_tokens","output_tokens","calls"),[r.get("usage",{}) for r in decisions]))
    e2e={}
    for key,rk in (("plain_pipeline","code"),("full_pipeline","rolling")):
        points=[]
        amounts=[]
        for row in rows:
            pieces=dict(context=row["context_seconds"],selection=row["ranks"][rk]["wall_seconds"],
                        test_selection=row["filter_costs"][key]["wall_seconds"],
                        build_and_test=row["reruns"][key]["wall_seconds"],
                        feedback=row["feedback_time"] if key=="full_pipeline" else 0)
            costs=[row["ranks"][rk]["usage"],row["filter_costs"][key]["usage"]]
            if key=="full_pipeline":
                costs.append(row["feedback_usage"])
            points.append(pieces)
            amounts.extend(costs)
        totals=[sum(p.values()) for p in points]
        e2e[key]=dict(total_seconds=sum(totals),median_seconds=median(totals),
                      stages=summary(points[0].keys(),points),
                      usage=summary(("input_tokens","output_tokens","calls"),amounts))
    return dict(commits=len(rows),ranks=ranks,reruns=reruns,e2e=e2e)


def table(header,rows):
    return "\n".join(["| "+" | ".join(header)+" |","| "+" | ".join("---" for _ in header)+" |",
                      *("| "+" | ".join(map(str,row))+" |" for row in rows)])


def report():
    spec,models,status=load_completed(recover_usage=True)
    if any(len(records)!=len(spec["cases"]) for records in models.values()):
        raise ValueError(f"Campaign incomplete: {status}")
    cases=spec["cases"]
    for model,rows in models.items():
        seen={}
        for row in sorted(rows,key=lambda r:(r["project"],r["date"],r["post"])):
            project=row["project"]
            prior=seen.setdefault(project,[])
            expected=[r for r in prior if r["date"]<row["date"]][-spec["memory"]:]
            if row["previous"] != expected:
                raise ValueError(f"Feedback sequence differs for {model}/{row['case']}")
            prior.append(row["memory"])
    stats={model:{"all":aggregate(rows),"projects":{p:aggregate([r for r in rows if r["project"]==p])
           for p in status[model]}} for model,rows in models.items()}
    save(OUTPUT/"results.json",dict(protocol=spec,status=status,models=stats))
    lines=["# Proposal 파이프라인 50커밋 평가","",
           "Coreutils 18 · Commons CSV 16 · Commons CLI 16. 후보 4,007개와 확인 양성 76개는 기존 순위 표와 동일.",
           "커밋당 최대 20개 변이 선택. 테스트 필터는 변이당 같은 25% 재실행 예산으로 비교.","",
           "## 변이 선택","",
           "두 모델에 같은 변경 전후 코드, 국소 구조, 과거 관측을 사용. 실행 피드백은 앞선 같은 프로젝트의 실제 실행만 반영.",""]
    rank_rows=[]
    filter_rows=[]
    e2e=[]
    for model,values in stats.items():
        all_values=values["all"]
        for method,label in RANK_NAMES.items():
            r=all_values["ranks"][method]
            rank_rows.append([MODEL_NAMES[model],label,*[f"{r['hits'][str(k)]}/{r['positives']}" for k in (5,10,20,50)],
                              f"{r['hits']['20']/r['candidates_reviewed']:.1%}",
                              f"{r['usage']['input_tokens']:,} / {r['usage']['output_tokens']:,}"])
        for method,label in FILTER_NAMES.items():
            r=all_values["reruns"][method]
            if method!="plain_pipeline":
                filter_rows.append([MODEL_NAMES[model],label,f"{r['scheduled']:,}/{r['possible']:,}",
                                    f"{r['returned']:,}",
                                    f"{r['relevant_observed']}/{r['relevant_selected']}",
                                    f"{r['bad_reuse']:,}/{r['known_skipped']:,}",
                                    f"{r['wall_seconds']:.1f}초",f"{r['filter_wall_seconds']:.1f}초"])
            if method in ("full_pipeline","plain_pipeline"):
                seconds=all_values["e2e"][method]
                e2e.append([MODEL_NAMES[model],label,r["relevant_observed"],f"{r['scheduled']:,}",
                            f"{seconds['median_seconds']:.1f}초",f"{seconds['total_seconds']:.1f}초",
                            f"{seconds['usage']['input_tokens']:,} / {seconds['usage']['output_tokens']:,}"])
    lines += [table(["모델","조건","R@5","R@10","R@20","R@50","확인 Precision@20","입력 / 출력 토큰"],rank_rows),"",
              "Precision은 상위 20개에서 확인 양성이 차지하는 비율의 하한. 판정 보류는 적중에서 제외.","",
              "## 같은 변이 집합에서의 테스트 필터링","",
              "각 모델의 이력·피드백 선택 결과를 고정. 실제 재실행으로 발견한 변이와 생략한 쌍의 재사용 오류를 별도 집계.","",
              table(["모델","조건","재실행 예정 / 전체","실제 반환된 관측","실제 적중 / 선택 양성","재사용 오류 / 판정 가능",
                     "빌드·실행 합","필터 판단 합"],filter_rows),"",
              "## 전체 파이프라인 비용","",
              "이력 없는 경로와 순차 피드백 경로는 각자 선택한 변이를 실행. 시간은 문맥 준비, 모델 선택, "
              "필터, 빌드·실행, 해당할 때 피드백의 커밋별 실측 단계 합. 오라클 준비와 모델 최초 로딩 제외.","",
              table(["모델","경로","실행에서 찾은 양성","예정된 실행 쌍","커밋 중앙 시간","전체 시간 합",
                     "입력 / 출력 토큰"],e2e),"",
              "[프로젝트별 결과와 비용](results.json)",""]
    (OUTPUT/"README.md").write_text("\n".join(lines),encoding="utf-8")
    print(OUTPUT/"README.md")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status",action="store_true")
    args=parser.parse_args()
    if args.status:
        print(json.dumps(load_completed()[2],indent=2))
    else:
        report()
