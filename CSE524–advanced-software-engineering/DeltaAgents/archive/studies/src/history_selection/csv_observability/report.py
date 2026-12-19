"""Evaluate frozen Java selections with two observation granularities on the same calls."""
import argparse
from collections import Counter
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

from probes import ARCHIVE, HERE, MODES, PROJECT, SIDES, TESTS, WORK, extract, load, save, sha, signature
from experiment import budget, hybrid, inputs
from consensus import agree
from evaluation import labels
from publish import table

OUTPUT=HERE.parent/"results/csv-observability"


def projected(data, coarse):
    def values(row):
        if not coarse:
            return row
        return {t: v.split("/",1)[0] if v is not None else None for t,v in row.items()}
    return {"original":values(data["original"]),"mutants":{k:{"outcomes":values(r["outcomes"])} for k,r in data["mutants"].items()}}


def outcomes(matrix, coarse):
    sides={}
    disagreements={}
    for side in SIDES:
        a,b=(projected(matrix[rep,side],coarse) for rep in ("first","second"))
        sides[side],stats=agree(a,b,side)
        disagreements[side]=stats["different_known_pairs"]
    return labels(sides["pre"],sides["post"]),disagreements


def union(a,b):
    if a is True or b is True:
        return True
    return False if a is False and b is False else None


def score(root, run):
    cases, choices, clocks, receipts=[],[],[],{}
    for src in sorted((root/PROJECT).iterdir()):
        plan, _, ids, _, rule, _, canon=inputs(src)
        k=budget(len(ids))
        methods={m:rank[:k] for m,rank in canon.items()}
        methods.update(parent_kill_count=rule[:k],hybrid=hybrid(rule,canon["rolling_groups"],k))
        junit=load(src/"evaluation.json")["labels"]
        matrix={}
        for rep in ("first","second"):
            for side in SIDES:
                a=load(run/src.name/rep/(side+".json"))
                matrix[rep,side]=a
                if a["revision"]!=plan[side] or a["post"]!=plan["post"] or set(a["mutants"])!=set(ids) or set(a["original"])!=set(TESTS):
                    raise ValueError("Different revision, probes or mutant population")
                missing=0;build_errors=0;issues=Counter()
                for row in a["mutants"].values():
                    if "error" in row:
                        build_errors+=1
                    elif set(row["outcomes"])!=set(TESTS):
                        raise ValueError("Probe result lost test IDs")
                    for issue in row.get("issues",{}).values():
                        issues["timeout" if issue=="timeout" else "jvm_exit"]+=1
                    missing+=sum(row["outcomes"].get(t) is None for t in TESTS)
                clocks.append({"case":plan["case"],"post":plan["post"],"replication":rep,"side":side,"mutants":len(ids),
                               "scheduled":len(ids)*len(TESTS),"unavailable":missing,"timeout_groups":issues["timeout"],
                               "jvm_exit_groups":issues["jvm_exit"],"build_errors":build_errors,
                               "setup_seconds":a["setup_seconds"],"build_seconds":sum(r["build_seconds"] for r in a["mutants"].values()),
                               "test_seconds":sum(r["test_seconds"] for r in a["mutants"].values()),"wall_seconds":a["seconds"]})
        coarse, coarse_diff=outcomes(matrix,True)
        fine, fine_diff=outcomes(matrix,False)
        by_test={"junit":{m:v["relevant"] for m,v in junit.items()},
                 "return_exception":{m:v["relevant"] for m,v in coarse.items()},
                 "value":{m:v["relevant"] for m,v in fine.items()},
                 "junit_or_value":{m:union(junit[m]["relevant"],fine[m]["relevant"]) for m in ids}}
        receipt={"fine":fine,"coarse":coarse,"selected":methods}
        receipts[src.name]=receipt
        common={m for m in ids if by_test["junit"][m] is True and by_test["value"][m] is True}
        record={"case":plan["case"],"post":plan["post"],"candidates":len(ids),"budget":k,"overlap_junit_value":len(common),
                "fine_pre_disagreements":fine_diff["pre"],"fine_post_disagreements":fine_diff["post"],
                "coarse_pre_disagreements":coarse_diff["pre"],"coarse_post_disagreements":coarse_diff["post"]}
        for op in MODES:
            record[op+"_positive_mutants"]=sum(any(w.startswith(op+"/") for w in row["witnesses"]) for row in fine.values())
        for observer, mapping in by_test.items():
            positive={m for m,v in mapping.items() if v is True}
            unknown={m for m,v in mapping.items() if v is None}
            record[observer+"_positives"]=len(positive)
            record[observer+"_unknown"]=len(unknown)
            base={"case":plan["case"],"post":plan["post"],"observer":observer,"selected":k}
            choices.append({**base,"method":"random_expected","hits":k*len(positive)/len(ids),
                            "unknown_selected":k*len(unknown)/len(ids)})
            for m,seq in methods.items():
                if len(seq)!=k or len(set(seq))!=k or set(seq)-set(ids):raise ValueError("Invalid frozen selection")
                choices.append({**base,"method":m,"hits":len(positive.intersection(seq)),"unknown_selected":len(unknown.intersection(seq))})
        cases.append(record)
    return cases,choices,clocks,receipts


def markdown(cases,choices,clocks,elapsed):
    names={"junit":"기존 JUnit", "return_exception":"일반 입력 · 정상/예외", "value":"같은 입력 · 출력값/예외 종류",
           "junit_or_value":"JUnit 또는 출력값"}
    lines=["# 일반 CSV 입력에서 커밋 관련 mutant를 더 관측할 수 있을까?","",
           "기존 16개 커밋의 선택 결과를 고정한 뒤, 모든 699개 후보에 88개 호출을 적용했다. "
           "각 호출은 두 차례 실행한 변경 전·후 mutant 및 원본의 관측이 일치해야 증거로 인정했다.","",
           "| 정답으로 사용한 관측 | 확인된 양성 | 판정 보류 | 양성 있는 커밋 | 규칙 | 이력 없는 모델 | 그룹 | 그룹 + 피드백 | 혼합 | 무작위 기대 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key,title in names.items():
        c=sum(r[key+"_positives"] for r in cases);u=sum(r[key+"_unknown"] for r in cases);n=sum(r[key+"_positives"]>0 for r in cases)
        hits=Counter()
        for r in choices:
            if r["observer"]==key:hits[r["method"]]+=r["hits"]
        lines.append(f"| {title} | {c} | {u} | {n} / 16 | {hits['parent_kill_count']} | {hits['no_history']} | "
                     f"{hits['grouped_history']} | {hits['rolling_groups']} | {hits['hybrid']} | {hits['random_expected']:.2f} |")
    n=sum(r["value_positives"] for r in cases);both=sum(r["overlap_junit_value"] for r in cases)
    lines+=["",f"출력값 기준 양성 {n}개 중 JUnit과 겹치는 것은 {both}개다. 같은 후보가 여러 호출에서 발견되면 커밋당 한 번만 셌다. "
             "순위는 기존 JUnit 이력으로 이미 결정했고 모든 방법의 선택 예산 합은 100개다.","",
             "| 커밋 | 후보 | JUnit 양성 | 정상/예외 양성 | 출력값 양성 | 출력값 보류 |","|---|---:|---:|---:|---:|---:|"]
    for r in sorted(cases,key=lambda x:int(x["case"].split("-")[1])):
        lines.append(f"| {r['case']} | {r['candidates']} | {r['junit_positives']} | {r['return_exception_positives']} | {r['value_positives']} | {r['value_unknown']} |")
    scheduled=sum(r["scheduled"] for r in clocks);missing=sum(r["unavailable"] for r in clocks)
    lines+=["",f"독립된 변경 전·후 측정 64개에서 mutant 빌드 시도 {sum(r['mutants'] for r in clocks):,}회, "
             f"예정한 호출 {scheduled:,}쌍 중 관측을 반환한 쌍 {scheduled-missing:,}개, 판정 불가 {missing:,}개. "
             f"병렬 CPU 실행의 경과 시간은 {elapsed/60:.1f}분이다. 고정 선택을 다른 입력으로 채점했으며 새 모델 추론은 0회다.","",
             "정상/예외와 출력값 비교는 같은 호출을 사용한다. JUnit과의 비교에는 입력과 관측 방식이 함께 달라진다. "
             "일반 읽기·쓰기 입력에서 확인한 관련성은 원래 결함의 검출률과 다른 지표다.","",
             "[실험 설계](../../csv_observability/README.md) · [커밋별 정답](commits.csv) · [커밋별 선택 적중](selection.csv) · "
             "[실제 빌드·테스트 시간](timing.csv) · [원본 측정과 증거 입력 ID](measurements.tar.gz)"]
    return "\n".join(lines)+"\n"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUTPUT)
    args=parser.parse_args();dest=args.output.resolve()
    if dest.exists():parser.error(f"Destination exists: {dest}")
    dest.parent.mkdir(parents=True,exist_ok=True)
    run=WORK/signature()
    with TemporaryDirectory() as tmp, TemporaryDirectory(dir=dest.parent) as stage:
        root=Path(tmp);extract(root)
        folder=Path(stage)/"export";folder.mkdir()
        cases,choices,clocks,receipts=score(root,run)
        if len(cases)!=16 or len(clocks)!=64 or sum(c["candidates"] for c in cases)!=699 or sum(c["budget"] for c in cases)!=100:
            raise ValueError("Incomplete functional cohort")
        attempts=[load(f) for f in sorted((run/"attempts").glob("*.json"))]
        if not attempts or attempts[-1]["errors"]:raise ValueError("No successful execution receipt")
        for name,rows in (("commits",cases),("selection",choices),("timing",clocks)):table(folder/(name+".csv"),rows)
        witnesses=Path(tmp)/"witnesses.json";save(witnesses,receipts)
        with tarfile.open(folder/"measurements.tar.gz","w:gz",compresslevel=5) as tar:
            tar.add(witnesses,arcname="witnesses.json",recursive=False)
            for f in sorted(run.rglob("*.json")):tar.add(f,arcname=str(f.relative_to(run)),recursive=False)
        elapsed=sum(a["seconds"] for a in attempts if a["jobs"])
        save(folder/"provenance.json",{"source_evidence_sha256":load(ARCHIVE/"provenance.json")["evidence_sha256"],
             "evidence_sha256":sha(folder/"measurements.tar.gz"),"execution_signature":signature(),
             "source_sha256":{p.name:sha(p) for p in HERE.iterdir() if p.is_file()},
             "tests":TESTS,"attempts":attempts,"elapsed_seconds":elapsed})
        (folder/"README.md").write_text(markdown(cases,choices,clocks,elapsed))
        folder.rename(dest)
    print(dest)


if __name__=="__main__":main()
