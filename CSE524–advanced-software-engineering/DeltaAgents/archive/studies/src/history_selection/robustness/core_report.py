"""Score frozen Coreutils choices against independently executed CLI inputs."""
import argparse
from collections import Counter
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

from core_holdout import ARGS, TEXT, PROJECT, WORK, registered_inputs, signature
from experiment import ARCHIVE, HERE, LAYOUTS, MODES, budget, extract, hybrid, inputs, load, ranking, save, sha
from consensus import agree
from evaluation import labels
from report import write_csv
from cli_cases import programs

OUTPUT=HERE/"results/coreutils-holdout"
MODEL=HERE/"results/selection-robustness"


def score(root, ranks, run):
    sizes=registered_inputs()
    cases,rows,timing,witnesses=[],[],[],{}
    for d in sorted((root/PROJECT).iterdir()):
        plan, _, ids, groups, rule, _, canon = inputs(d)
        k=budget(len(ids))
        by_distance=[r["id"] for r in sorted(plan["candidates"],key=lambda r:(r["distance"],r["id"]))]
        expected=sum(sizes[program] for program in programs(plan))
        matrix={}
        for side in ("pre","post"):
            for rep in ("first","second"):
                r=load(run/d.name/rep/(side+".json"))
                if r["post"]!=plan["post"] or r["revision"]!=plan[side] or set(r["mutants"])!=set(ids) or len(r["original"])!=expected:
                    raise ValueError("Coreutils input/identity mismatch")
                matrix[rep,side]=r
                n=sum(v is not None for item in r["mutants"].values() for v in item["outcomes"].values())
                timing.append({"case":plan["case"],"post":plan["post"],"replication":rep,"side":side,"mutants":len(ids),
                               "scheduled":expected*len(ids),"returned":n,
                               "build_errors":sum("error" in item for item in r["mutants"].values()),
                               "setup_seconds":r["setup_seconds"],"build_seconds":sum(item["build_seconds"] or 0 for item in r["mutants"].values()),
                               "test_seconds":sum(item["test_seconds"] or 0 for item in r["mutants"].values()),"wall_seconds":r["seconds"]})
        pre,ap=agree(matrix["first","pre"],matrix["second","pre"],"pre")
        post,bp=agree(matrix["first","post"],matrix["second","post"],"post")
        new=labels(pre,post)
        old=load(d/"evaluation.json")["labels"]
        good={m for m,v in new.items() if v["relevant"] is True}
        unknown={m for m,v in new.items() if v["relevant"] is None}
        old_good={m for m,v in old.items() if v["relevant"] is True}
        ident={"case":plan["case"],"post":plan["post"]}
        cases.append({**ident,"programs":",".join(programs(plan)),"candidates":len(ids),"budget":k,"inputs":expected,
                      "old_positives":len(old_good),"new_positives":len(good),"old_and_new":len(old_good&good),
                      "old_only_confirmed":len(old_good-good),"new_only_confirmed":len(good-old_good),"new_unknown":len(unknown),
                      "new_original_unavailable_pre":sum(v is None for v in pre["original"].values()),
                      "new_original_unavailable_post":sum(v is None for v in post["original"].values()),
                      "pre_different_pairs":ap["different_known_pairs"],"post_different_pairs":bp["different_known_pairs"]})
        witnesses[d.name]=new
        gpu=load(ranks/PROJECT/d.name/"gpu.json")
        if gpu["post"]!=plan["post"]:raise ValueError("Rank provenance mismatch")
        for layout in LAYOUTS:
            orders={}
            for m in MODES:
                if layout=="ascending":orders[m]=canon[m]
                else:
                    job=gpu["layouts"][layout][m]
                    orders[m]=ranking(ids,job["margins"],groups if m!="no_history" else None)
                    if orders[m][:k]!=job["selected"]:raise ValueError("Rank replay mismatch")
            methods={m:seq[:k] for m,seq in orders.items()}
            methods.update(parent_kill_count=rule[:k],hybrid=hybrid(rule,orders["rolling_groups"],k),
                           hybrid_no_history=hybrid(rule,orders["no_history"],k),hybrid_distance=hybrid(rule,by_distance,k))
            nominal=load(ranks/PROJECT/d.name/"selections.json")["selected"] if layout=="ascending" else {}
            for m,seq in methods.items():
                chosen=set(seq)
                if len(chosen)!=k or chosen-set(ids) or (m in nominal and seq!=nominal[m]):
                    raise ValueError("Invalid frozen selection")
                rows.append({**ident,"layout":layout,"method":m,"selected":k,"old_hits":len(old_good&chosen),
                             "new_hits":len(good&chosen),"new_unknown_selected":len(unknown&chosen),
                             "hit_on_both":len(good&old_good&chosen),"new_only_hit":len((good-old_good)&chosen)})
    return cases,rows,timing,witnesses


def markdown(cases,rows,clocks,elapsed):
    n=sum(r["new_positives"] for r in cases)
    overlap=sum(r["old_and_new"] for r in cases)
    old=sum(r["old_positives"] for r in cases)
    undecided=sum(r["new_unknown"] for r in cases)
    count=sum(r["new_positives"]>0 for r in cases)
    names={"ascending":"기준","descending":"역순","hashed":"고정 해시 순서"}
    lines=["# 새 CLI 입력에서의 Coreutils 선택 성능","",
           f"같은 18개 커밋의 2,765개 후보에서 기존 선택을 고정하고 11개 명령에 새 입력을 적용했다. "
           f"새 입력에서 확인한 관련 mutant는 {n}개({count}개 커밋), 판정 보류는 {undecided}개다. "
           f"기존 입력의 양성 {old}개와 겹치는 것은 {overlap}개이며, 새로 관련성을 확인한 후보는 {n-overlap}개다.","",
           "| 필드 순서 | 부모 kill 수 | 이력 없는 모델 | 그룹 | 그룹 + 피드백 | 혼합 | 혼합(이력 없는 모델) | 혼합(변경 줄 거리) |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    wins=Counter()
    for layout in LAYOUTS:
        sample=[r for r in rows if r["layout"]==layout]
        hit=Counter()
        for r in sample:hit[r["method"]]+=r["new_hits"]
        for m in ("rolling_groups","hybrid"):wins[m]+=hit[m]>hit["parent_kill_count"]
        values=[names[layout],*[str(hit[m]) for m in ("parent_kill_count","no_history","grouped_history","rolling_groups","hybrid","hybrid_no_history","hybrid_distance")]]
        lines.append("| "+" | ".join(values)+" |")
    lines+=["",f"방법별 예산 합은 168개다. 부모 규칙을 앞선 필드 순서는 그룹 + 피드백 {wins['rolling_groups']}/3개, "
            f"혼합 {wins['hybrid']}/3개였다. 변경 줄 거리 대조는 혼합 정책과 같은 수의 자리를 부모 규칙에 주고 나머지를 변경 위치와 가까운 후보로 채운다. 새 입력은 기존 프롬프트·피드백·부모 kill 수 어느 쪽에도 사용하지 않았다.","",
            "## 커밋별 비교","",
            "| 커밋 | 명령 | 기존 양성 | 새 양성 | 공통 양성 | 새 입력의 보류 | 부모 규칙 / 그룹 + 피드백 / 혼합 적중 (기준 순서) |",
            "|---|---|---:|---:|---:|---:|---:|"]
    indexed={(r["case"],r["method"]):r["new_hits"] for r in rows if r["layout"]=="ascending"}
    for r in sorted(cases,key=lambda c:int(c["case"])):
        case=r["case"];scores=" / ".join(str(indexed[case,m]) for m in ("parent_kill_count","rolling_groups","hybrid"))
        lines.append(f"| {case} | {r['programs']} | {r['old_positives']} | {r['new_positives']} | {r['old_and_new']} | {r['new_unknown']} | {scores} |")
    lines+=["","각 후보는 부모·현재 버전에서 독립적으로 두 번 실행했다. 같은 입력에서 현재 mutant가 부모 mutant와 현재 원본 양쪽과 달라야 양성이다. "
            "한 입력 모음에서만 양성인 후보에는 다른 모음에서 판정 보류인 경우도 포함된다. "
            "원래 커밋과 파일 fixture를 공유하므로 커밋 바깥으로의 일반화는 이 실험 범위 밖이다.","",
            f"mutant 빌드 시도 {sum(r['mutants'] for r in clocks):,}회, 예정한 실행 {sum(r['scheduled'] for r in clocks):,}쌍, "
            f"관측 반환 {sum(r['returned'] for r in clocks):,}쌍, CPU 병렬 실측 {elapsed/60:.1f}분. 새 모델 호출은 0회다.","",
            "[실험 설계와 재현](../../robustness/core-holdout.md) · [커밋별 정답](commits.csv) · "
            "[커밋별 선택](selection.csv) · [시간과 반환 수](timing.csv) · [원본 관측](measurements.tar.gz)"]
    return "\n".join(lines)+"\n"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUTPUT)
    args=parser.parse_args();dest=args.output.resolve()
    if dest.exists():parser.error(f"Destination exists: {dest}")
    dest.parent.mkdir(parents=True,exist_ok=True);run=WORK/signature()
    with TemporaryDirectory() as tmp,TemporaryDirectory(dir=dest.parent) as stage:
        base=Path(tmp);root=base/"prior";root.mkdir();extract(root)
        ranks=base/"ranks";ranks.mkdir()
        receipt=load(MODEL/"summary.json")
        archive=MODEL/"measurements.tar.gz"
        if sha(archive)!=receipt["evidence_sha256"] or receipt["source_evidence_sha256"]!=load(ARCHIVE/"provenance.json")["evidence_sha256"]:
            raise ValueError("Model receipt identity mismatch")
        with tarfile.open(archive) as tar:
            parts=[m for m in tar if m.isfile() and Path(m.name).parts[0]==PROJECT and Path(m.name).name in ("gpu.json","selections.json")]
            tar.extractall(ranks,members=parts,filter="data")
        cs,rows,clocks,witness=score(root,ranks,run)
        if len(cs)!=18 or len(clocks)!=72 or len(rows)!=18*3*7 or sum(r["budget"] for r in cs)!=168:
            raise ValueError("Incomplete Coreutils holdout")
        folder=Path(stage)/"export";folder.mkdir()
        for name,data in (("commits",cs),("selection",rows),("timing",clocks)):write_csv(folder/(name+".csv"),data)
        attempts=[load(f) for f in sorted((run/"attempts").glob("*.json"))]
        if not attempts or attempts[-1]["failures"]:raise ValueError("No successful measurement receipt")
        elapsed=sum(a["seconds"] for a in attempts if a["jobs"])
        wf=base/"witnesses.json";save(wf,witness)
        with tarfile.open(folder/"measurements.tar.gz","w:gz",compresslevel=5) as tar:
            tar.add(wf,arcname=wf.name,recursive=False)
            for f in sorted(run.rglob("*.json")):tar.add(f,arcname=str(f.relative_to(run)),recursive=False)
        save(folder/"provenance.json",{"baseline_sha256":receipt["source_evidence_sha256"],"model_sha256":receipt["evidence_sha256"],
             "evidence_sha256":sha(folder/"measurements.tar.gz"),"source_sha256":{p:sha(Path(__file__).with_name(p)) for p in
             ("core_holdout.py","core_report.py","core-holdout.md")},"inputs_by_program":registered_inputs(),"args":ARGS,"text":TEXT,
             "attempts":attempts,"elapsed_seconds":elapsed,"execution_signature":signature()})
        (folder/"README.md").write_text(markdown(cs,rows,clocks,elapsed))
        folder.rename(dest)
    print(dest)


if __name__=="__main__":main()
