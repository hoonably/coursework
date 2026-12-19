"""Compare true, structured-only and token-length-matched feedback on frozen references."""
import argparse
from collections import Counter
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

from experiment import ARCHIVE, HERE, LAYOUTS, PROJECTS, budget, digest, extract, folders, inputs, load, ranking, render, save, sha
from feedback import CONDITIONS, WORK, intervention, signature
from report import write_csv

OUTPUT=HERE/"results/feedback-content"
MODEL=HERE/"results/selection-robustness"


def read_witnesses(project):
    name="coreutils-holdout" if project==PROJECTS[0] else "csv-observability"
    base=HERE/"results"/name
    archive=base/"measurements.tar.gz"
    provenance=load(base/"provenance.json")
    if sha(archive)!=provenance["evidence_sha256"]:
        raise ValueError("Independent measurement checksum mismatch")
    root_hash=provenance.get("baseline_sha256") or provenance["source_evidence_sha256"]
    if root_hash!=load(ARCHIVE/"provenance.json")["evidence_sha256"]:
        raise ValueError("Holdout used a different cohort archive")
    with tarfile.open(archive) as tar:
        return json.load(tar.extractfile("witnesses.json")),provenance["evidence_sha256"]


def score(root,model,run,held):
    results,costs=[],[]
    for case in folders():
        src=root/case
        plan,_,ids,groups,_,sources,canon=inputs(src)
        ident={"project":plan["project"],"case":plan["case"],"post":plan["post"]}
        k=budget(len(ids))
        previous=load(src/"online.json")["previous"][-3:]
        archive=load(model/case/"gpu.json")
        new=load(run/case/"feedback.json")
        if new["post"]!=plan["post"] or archive["post"]!=plan["post"]:raise ValueError("Wrong commit")
        alt=held[plan["project"]][case.name]
        if plan["project"]==PROJECTS[1]:alt=alt["fine"]
        original=load(src/"evaluation.json")["labels"]
        if set(original)!=set(ids) or set(alt)!=set(ids):raise ValueError("Wrong held-out population")
        for layout in LAYOUTS:
            if layout=="ascending":
                full=canon["rolling_groups"][:k]; grouped=canon["grouped_history"][:k]
                prior_tokens=sources["rolling_groups"]["cost"]["rolling_groups"]["input_tokens"]
            else:
                prior=archive["layouts"][layout]
                full=prior["rolling_groups"]["selected"];grouped=prior["grouped_history"]["selected"]
                prior_tokens=prior["rolling_groups"]["cost"]["input_tokens"]
            methods={"full":full,"grouped":grouped}
            variants=new["layouts"][layout]
            if not previous:
                if variants!={"reuse_original":True} or full!=grouped:
                    raise ValueError("Cold-start selectors differ")
                methods.update({c:full for c in CONDITIONS})
            else:
                prompts=[render(p,layout) for p in sources["rolling_groups"]["prompts"]["rolling_groups"]]
                for c in CONDITIONS:
                    v=variants[c]
                    texts=[intervention(p)[0] for p in prompts] if c=="structured" else prompts
                    if digest(json.dumps(texts,ensure_ascii=False).encode())!=v["prompt_sha256"]:
                        raise ValueError("Cannot reconstruct intervention text")
                    chosen=ranking(ids,v["margins"],groups)[:k]
                    if chosen!=v["selected"]:raise ValueError("Selection differs from scores")
                    if c=="masked" and (v["cost"]["input_tokens"]!=prior_tokens or v["masked_tokens"]<=0):
                        raise ValueError("Intervention lost token-length parity")
                    costs.append({**ident,"layout":layout,"condition":c,"candidate_scores":len(ids),
                                  "original_input_tokens":prior_tokens,"masked_tokens":v.get("masked_tokens",0),
                                  "overlapping_summary_tokens":v.get("overlapping_summary_tokens",0),**v["cost"]})
                    methods[c]=chosen
            for observer,truth in (("original",original),("holdout",alt)):
                positive={x for x,y in truth.items() if y["relevant"] is True}
                unknown={x for x,y in truth.items() if y["relevant"] is None}
                for m,seq in methods.items():
                    chosen=set(seq)
                    if len(chosen)!=k or chosen-set(ids):raise ValueError("Invalid selection")
                    results.append({**ident,"observer":observer,"layout":layout,"method":m,"has_feedback":bool(previous),
                                    "selected":k,"hits":len(positive&chosen),"unknown":len(unknown&chosen),"shared_with_full":len(chosen&set(full))})
    return results,costs


def markdown(rows,costs,elapsed,gpus):
    orders={"ascending":"기준","descending":"역순","hashed":"고정 해시 순서"}
    names={PROJECTS[0]:"Coreutils",PROJECTS[1]:"Commons CSV"}
    lines=["# 이전 피드백에서 자연어 설명이 기여했는가?","",
           "같은 과거 실행 이력에서 설명만 제거하거나 설명 내부 토큰을 가렸다. 숫자·날짜·커밋 정보와 후보 그룹은 유지했다. "
           "모든 방법의 적중은 동일 선택 예산에서 두 번 확인한 관련 mutant 수다.","",
           "| 프로젝트 | 평가 입력 | 키 순서 | 그룹만 | 실행 수치만¹ | 문장 마스킹 | 원래 피드백 |",
           "|---|---|---|---:|---:|---:|---:|"]
    strict={}
    for p in PROJECTS:
        for obs in ("original","holdout"):
            strict[p,obs]=0
            for layout in LAYOUTS:
                h=Counter()
                for r in rows:
                    if (r["project"],r["observer"],r["layout"])==(p,obs,layout):h[r["method"]]+=r["hits"]
                strict[p,obs]+=h["full"]>max(h["structured"],h["masked"])
                lines.append(f"| {names[p]} | {'기존' if obs=='original' else '별도'} | {orders[layout]} | "
                             f"{h['grouped']} | {h['structured']} | {h['masked']} | {h['full']} |")
    lines+=["","¹ 자연어를 제외한 이전 커밋 식별자·날짜·관측 mutant 수·실행 쌍 수·witness 수.","",
            f"별도 입력에서 원래 설명이 두 대조보다 더 많은 관련 mutant를 선택한 순서는 Coreutils {strict[PROJECTS[0],'holdout']}/3개, "
            f"Commons CSV {strict[PROJECTS[1],'holdout']}/3개다. 마스킹은 인공적인 문맥이므로 원래 설명과의 차이만으로 의미 이해를 입증할 수 없다.",""]
    mask=[r for r in costs if r["condition"]=="masked"]
    fraction=sum(r["masked_tokens"] for r in mask)/sum(r["overlapping_summary_tokens"] for r in mask)
    warm={(r["project"],r["case"]) for r in rows if r["has_feedback"]}
    lines += [f"과거 피드백이 있는 {len(warm)}/34개 커밋에 새 추론을 수행했다. 마스킹한 모든 커밋·순서에서 입력 토큰 수가 원래와 같았다. "
              f"설명 문자열과 겹치는 토큰의 {fraction:.1%}를 치환했고 JSON 경계에 걸친 나머지는 보존했다. "
              f"실제 새 점수 {sum(r['candidate_scores'] for r in costs):,}개, 입력 {sum(r['input_tokens'] for r in costs):,}토큰, "
              f"GPU {len(gpus)}장으로 측정한 경과 시간 {elapsed/60:.1f}분. 원래 정책의 관측 이력을 고정했기 때문에 각 조건을 장기간 독립 실행한 결과와는 범위가 다르다.","",
              "[실험 설계](../../robustness/feedback.md) · [커밋별 선택](selection.csv) · [토큰·시간](inference.csv) · [원본 점수](measurements.tar.gz)"]
    return "\n".join(lines)+"\n"


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,default=OUTPUT)
    dest=p.parse_args().output.resolve()
    if dest.exists():p.error(f"Destination exists: {dest}")
    dest.parent.mkdir(exist_ok=True,parents=True);run=WORK/signature()
    with TemporaryDirectory() as tmp,TemporaryDirectory(dir=dest.parent) as stage:
        base=Path(tmp);src=base/"base";src.mkdir();extract(src);model=base/"model";model.mkdir()
        archive=MODEL/"measurements.tar.gz";meta=load(MODEL/"summary.json")
        if sha(archive)!=meta["evidence_sha256"] or meta["source_evidence_sha256"]!=load(ARCHIVE/"provenance.json")["evidence_sha256"]:
            raise ValueError("Alternate rank archive checksum mismatch")
        with tarfile.open(archive) as tar:
            tar.extractall(model,members=[m for m in tar if m.isfile() and m.name.endswith("/gpu.json")],filter="data")
        held={};hashes={}
        for project in PROJECTS:held[project],hashes[project]=read_witnesses(project)
        rows,costs=score(src,model,run,held)
        if len(rows)!=34*3*2*4:raise ValueError("Incomplete feedback intervention")
        attempts=[load(f) for f in sorted((run/"attempts").glob("*.json"))]
        if not attempts or attempts[-1]["errors"]:raise ValueError("No successful execution receipt")
        folder=Path(stage)/"export";folder.mkdir()
        write_csv(folder/"selection.csv",rows);write_csv(folder/"inference.csv",costs)
        with tarfile.open(folder/"measurements.tar.gz","w:gz",compresslevel=5) as tar:
            for f in sorted(run.rglob("*.json")):tar.add(f,arcname=str(f.relative_to(run)),recursive=False)
        elapsed=sum(a["seconds"] for a in attempts if a["jobs"])
        save(folder/"provenance.json",{"evidence_sha256":sha(folder/"measurements.tar.gz"),"holdout_sha256":hashes,
             "baseline_sha256":meta["source_evidence_sha256"],"alternate_ranks_sha256":meta["evidence_sha256"],
             "source_sha256":{p:sha(Path(__file__).with_name(p)) for p in ("feedback.py","feedback_report.py","feedback.md")},
             "attempts":attempts,"execution_signature":signature(),"elapsed_seconds":elapsed})
        (folder/"README.md").write_text(markdown(rows,costs,elapsed,{g for a in attempts if a["jobs"] for g in a["gpus"]}))
        folder.rename(dest)
    print(dest)


if __name__=="__main__":main()
