"""Render the 34-commit comparison from cached scores and timing receipts."""
import json
from pathlib import Path

from display_names import SOL_LOW
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

REPO = Path(__file__).resolve().parents[3]
CACHE = REPO/".local/datasets/mutation-selection"
ROOT = CACHE/"full-cohort-paired24"
RUN = CACHE/"sol-low-full-cohort-v1"
OUT = CACHE/"vllm-paired-bi-v3"
MODELS = ("qwen4", "qwen8", "coder30", "qwen32")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


LABELS = {"distance": "Change-line distance", "static_xgb": "Static XGBoost",
          "sol_xgb": f"{SOL_LOW} + XGBoost", "qwen_xgb": "Qwen3-8B + XGBoost", "sol": f"{SOL_LOW} paired ±24",
          "qwen4": "Qwen3-4B", "qwen8": "Qwen3-8B",
          "coder30": "Qwen3-Coder-30B-A3B", "qwen32": "Qwen3-32B"}
COLORS = ("#929AA6","#545E6E","#235B99","#385F3C","#BF4927","#628C46","#197C72","#8860A8","#5678B8")
LINESTYLES = (":","--","-.","--","-","--","-","-.",":")
OUTPUT = CACHE/"archive/full-cohort-evaluation"


def sol_timing(directory, commits):
    wanted = {c["post"] for c in commits}
    receipts = [(p, read(p)) for p in sorted((RUN/"answers"/directory).glob("*.json"))
                if p.stem.split("-")[0] in wanted]
    if not receipts:
        raise ValueError(f"No receipts for {directory}")
    ends = [p.stat().st_mtime for p,_ in receipts]
    starts = [at - r["seconds"] for at,(_,r) in zip(ends,receipts,strict=True)]
    # Gaps between separate archived campaigns should not count as work.
    active = []
    for start,end in sorted(zip(starts,ends,strict=True)):
        if active and start <= active[-1][1]:
            active[-1][1] = max(active[-1][1],end)
        else:
            active.append([start,end])
    return dict(calls=len(receipts), call_median_seconds=median(r["seconds"] for _,r in receipts),
                active_seconds=sum(b-a for a,b in active))


def qwen_timing(model):
    timing_files = (ROOT/model/"history-timing.json",
                    OUT/model/"development-timing.json",
                    OUT/model/"holdout-timing.json")
    clean = mixed = 0.0
    timed_packets = set()
    for path in timing_files:
        for batch in read(path)["batches"]:
            timed_packets.update(key for variant,key in batch["keys"] if variant=="pair24")
            widths = {v for v,_ in batch["keys"]}
            if widths == {"pair24"}:
                clean += batch["seconds"]
            elif "pair24" in widths:
                mixed += batch["seconds"]
    runtime = read(ROOT/model/"runtime.json")
    protocol = read(ROOT/"protocol.json")
    jobs = [j for j in protocol["jobs"] if j["variant"]=="pair24"]
    if {j["name"] for j in jobs} != timed_packets:
        raise ValueError(f"Incomplete timing coverage for {model}: {len(timed_packets)}/{len(jobs)}")
    receipts = [read((ROOT if j["stage"]=="history" else OUT)/model/"answers/pair24"/(j["name"]+".json"))
                for j in jobs]
    format_counts = dict(invalid=sum(not r["exact"] for r in receipts),
                         missing_ids=sum(r["missing"] for r in receipts),
                         duplicate_rank_slots=sum(r["rank_ties"] for r in receipts))
    return dict(batch_seconds_clean=clean,batch_seconds_mixed=mixed,
                extension_wall_seconds=read(ROOT/"qwen-extension.json")[model]["seconds"],
                gpu=runtime["physical_gpu"], vllm=runtime["vllm"], torch=runtime["torch"],
                history_parity=runtime["parity"], format=format_counts)


def save_curve(methods):
    fig, axes = plt.subplots(1,2,sharey=False,figsize=(12.0,5.45),dpi=170)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=.087,right=.976,top=.78,bottom=.286,wspace=.28)
    fig.text(.087,.93,"Recall by per-commit review budget",fontsize=20,fontweight="bold",color="#18253A")
    fig.text(.087,.875,"Fixed paired ±24-line comparison · chronological XGBoost · 3,464 candidates",
             fontsize=10.5,color="#526176")
    for ax,key,title in zip(axes,("all","last8"),("All 34 commits","Latest 8 commits"),strict=True):
        maximum=max(m[key]["recall"][-1] for m in methods.values())
        ax.set(xlim=(0,50),ylim=(0,max(.15,maximum)*1.14),xticks=(0,5,10,20,30,40,50))
        ax.set_title(f"{title} · {methods['sol'][key]['positives']} confirmed",loc="left",fontsize=11.5,fontweight="bold")
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.grid(axis="y",color="#E1E7EF")
        ax.set_axisbelow(True)
        ax.spines[["top","right"]].set_visible(False)
        ax.set_xlabel("Maximum candidates reviewed per commit (K)",labelpad=8,fontsize=9.5)
        for (m,label),color,ls in zip(LABELS.items(),COLORS,LINESTYLES,strict=True):
            ax.step(range(51),methods[m][key]["recall"],where="post",label=label,color=color,
                    linestyle=ls,linewidth=2.2 if m=="sol" else 1.75)
    axes[0].set_ylabel("Recall of confirmed relevant mutants",fontsize=9.5)
    handles, labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,.044),ncol=4,frameon=False,
               fontsize=9.4,handlelength=2.7,labelspacing=.8,columnspacing=2.8)
    fig.savefig(OUTPUT/"recall.png",facecolor="white")


def leave_one_out(row_set, post):
    rows=[r for r in row_set if r["post"] != post]
    ranks=[r for row in rows for r in row["positive_ranks"]]
    return {str(k):sum(r<=k for r in ranks)/len(ranks) for k in (5,10,20,50)}


def render():
    results=read(ROOT/"results.json")
    methods=results["methods"]
    OUTPUT.mkdir(parents=True,exist_ok=True)
    dominant=max(methods["sol"]["all"]["rows"],key=lambda r:len(r["positive_ranks"]))
    rows=[]
    for name in LABELS:
        m=methods[name]
        if name=="sol":
            timing=sol_timing(f"paired-ranking-v1/pair24",m["all"]["rows"])
            ext=read(ROOT/"sol-extension.json")
            timing["extension_wall_seconds"]=ext["end"]-ext["start"]
            assert timing["calls"]==m["usage"]["calls"]
            timer=f"{timing['active_seconds']:.1f}초 활성 구간 · 추가 {timing['extension_wall_seconds']:.1f}초"
        elif name=="sol_xgb":
            parts=[sol_timing(d,m["all"]["rows"]) for d in ("commit","r24")]
            timing=dict(active_seconds=sum(p["active_seconds"] for p in parts),stages=parts,cpu_seconds=m["cpu_seconds"])
            timer=f"{timing['active_seconds']:.1f}초 활성 구간 + CPU {m['cpu_seconds']:.2f}초"
        elif name=="qwen_xgb":
            timing=dict(batch_seconds_clean=m["usage"]["seconds"],cpu_seconds=m["cpu_seconds"])
            timer=f"{timing['batch_seconds_clean']:.1f}초 GPU 배치 합 + CPU {m['cpu_seconds']:.2f}초"
        elif name in MODELS:
            timing=qwen_timing(name)
            batch=timing["batch_seconds_clean"]+timing["batch_seconds_mixed"]
            timer=f"{batch:.1f}초 GPU 배치 합 · 추가 {timing['extension_wall_seconds']:.1f}초"
        else:
            timing=dict(cpu_seconds=m["cpu_seconds"])
            timer=f"CPU {m['cpu_seconds']:.3f}초"
        m["timing"]=timing
        m["all_without_largest_commit"]=leave_one_out(m["all"]["rows"],dominant["post"])
        cost=m.get("usage",{})
        tokens=f"{cost.get('input_tokens',0):,} / {cost.get('output_tokens',0):,}"
        values=" | ".join(f"{100*m['all']['recall'][k]:.1f}%" for k in (5,10,20,50))
        rows.append(f"| {LABELS[name]} | {values} | {100*m['all']['mean_recall_1_to_50']:.1f}% | {tokens} | {timer} |")
    results["largest_positive_commit"]=dominant
    (OUTPUT/"results.json").write_text(json.dumps(results,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    save_curve(methods)
    hdr="""# 34-commit mutation ranking

Coreutils 18커밋, Commons CSV 16커밋, 후보 3,464개, 확인된 관련 mutant 68개. 공개한 전후 ±24줄, 최대 24후보 묶음과 등급·상대 순위·거리 결합을 고정했다. Qwen은 공개한 BF16 greedy, thinking off, vLLM BI=1과 compact JSON 응답을 사용했다. 커밋 요약은 양쪽이 같은 캐시를 사용했다.

![검토 예산별 Recall](recall.png)

| 방법 | R@5 | R@10 | R@20 | R@50 | 평균 R@1–50 | 입력 / 출력 토큰 | 시간 |
|---|---:|---:|---:|---:|---:|---:|---|
"""
    tail="""

- Recall 분모는 전체에서 확인된 관련 mutant 68개다. 39개가 한 커밋에 모여 있다. 이 커밋을 뺀 결과와 마지막 8커밋의 곡선은 [결과 JSON](results.json)에 있다.
- XGBoost는 프로젝트별 시간순으로 한 커밋씩 평가했다. 마지막 8커밋 안에서도 앞선 커밋이 있으면 학습에 포함하는 방식이라, 8개 모두를 같은 학습 이력으로 평가한 기존 표와 점수가 달라질 수 있다. 해당 커밋 이전에 두 클래스의 학습 라벨이 없으면 거리 순위로 평가했다. 판정 보류는 XGBoost 학습에서는 제외하고 검토 후보에는 포함했다.
- 토큰은 34커밋의 입력과 출력 합이다. 순위가 공유하는 Sol 커밋 요약은 Sol + XGBoost 행에 넣었다. Qwen 토큰은 로컬 토크나이저 기준이다.
- Sol 활성 구간은 저장된 호출의 시작·종료 구간을 합친 값으로, 서로 겹친 시간은 한 번만 세고 캠페인 사이 공백은 제외한다. Qwen 시간은 GPU 배치 합이며, 일부 두 문맥 폭 혼합 배치가 포함된다. 추가 시간은 새 17커밋 실행의 경과 시간이다. 두 모델 시간은 측정 범위가 다르다. Qwen의 새 실행 경과에는 로드와 배치 재현성 확인도 포함된다.
- 전체 34커밋에는 기존 개발·설정 선택 사례가 포함돼 있다. 마지막 8커밋도 이전 분석에서 사용했다.
"""
    (OUTPUT/"README.md").write_text(hdr+"\n".join(rows)+tail,encoding="utf-8")


if __name__=="__main__":
    render()
