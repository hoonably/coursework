"""Render the matched 50-commit result using the original chart styling."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from report_full_cohort import COLORS, LABELS, LINESTYLES
from report_cli_expansion import RUN, read, recall, ranks

OUT = RUN/"all-methods-report"

GROUPS = (("coreutils-18","Coreutils", "recall-coreutils.png"),
          ("commons-csv-16","Commons CSV","recall-commons-csv.png"),
          ("commons-cli-expansion","Commons CLI","recall-commons-cli.png"))
K = (5,10,20,50)


def cohort_metrics(rows):
    positive_ranks=ranks(rows)
    return dict(commits=len(rows),positives=len(positive_ranks),
                recall=[recall(positive_ranks,k) for k in range(51)],
                hits={str(k):sum(r<=k for r in positive_ranks) for k in K}, rows=rows)


def figure(methods, panels, subtitle, path):
    count=len(panels)
    fig, axes=plt.subplots(1,count,figsize=(12,5.45) if count==2 else (8.9,5.15),
                           dpi=170,squeeze=False)
    left=.087 if count==2 else .105
    fig.subplots_adjust(left=left,right=.972,top=.78,bottom=.28,wspace=.28)
    fig.text(left,.93,"Recall by per-commit review budget",fontsize=19,fontweight="bold",color="#18253A")
    fig.text(left,.875,subtitle,fontsize=10.5,color="#526176")
    for index, (ax, (group,title)) in enumerate(zip(axes[0],panels,strict=True)):
        maximum=max(methods[m][group]["recall"][-1] or 0 for m in LABELS)
        ax.set(xlim=(0,50),ylim=(0,min(1.04,max(.15,maximum)*1.14)),xticks=(0,5,10,20,30,40,50))
        ax.set_title(title,loc="left",fontsize=11.5,fontweight="bold")
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.grid(axis="y",color="#E1E7EF")
        ax.set_axisbelow(True)
        ax.spines[["top","right"]].set_visible(False)
        ax.set_xlabel("Maximum candidates reviewed per commit (K)",labelpad=8,fontsize=9.5)
        if index==0:
            ax.set_ylabel("Recall of confirmed relevant mutants",fontsize=9.5)
        for (m,label), color, ls in zip(LABELS.items(),COLORS,LINESTYLES,strict=True):
            ax.step(range(51),methods[m][group]["recall"],where="post",label=label,color=color,
                    linestyle=ls,linewidth=2.2 if m=="sol" else 1.75)
    handles, labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,.039),
               ncol=3,frameon=False,fontsize=8.7,handlelength=2.5,
               labelspacing=.8,columnspacing=1.65)
    fig.savefig(path,facecolor="white")
    plt.close(fig)


def render_figures(summary, output):
    methods = summary["methods"]
    latest = methods["sol"]["latest"]
    combined = methods["sol"]["combined"]
    subtitle = "Fixed paired ±24-line comparison · chronological XGBoost"
    figure(methods, (("combined", f"All {combined['commits']} commits · {combined['positives']} confirmed"),
                     ("latest", f"Latest {latest['commits']} commits · {latest['positives']} confirmed")),
           f"{subtitle} · {summary['candidates']:,} candidates", output / "recall.png")
    for group, title, filename in GROUPS:
        cell = methods["sol"][group]
        figure(methods, ((group, f"{title} · {cell['commits']} commits · {cell['positives']} confirmed"),),
               subtitle, output / filename)


def main():
    old=read(RUN.parent/"archive/full-cohort-evaluation/results.json")
    new=read(RUN/"all-methods-results.json")
    cohort=read(RUN/"cohort.json")["cases"]
    recent={r["post"] for r in old["methods"]["sol"]["last8"]["rows"]}
    recent.update(c["post"] for c in cohort[-4:])
    methods={}
    candidate_count=old["candidates"]+new["candidates"]
    for name in LABELS:
        orig=old["methods"][name]
        extra=new["methods"][name]
        rows=[*orig["all"]["rows"],*extra["rows"]]
        if len({r["post"] for r in rows})!=50 or len(ranks(rows))!=76:
            raise ValueError(f"Coverage or label mismatch for {name}")
        cells={"combined":cohort_metrics(rows),
               "latest":cohort_metrics([r for r in rows if r["post"] in recent])}
        cells.update({p:cohort_metrics([r for r in rows if r["project"]==p]) for p,_,_ in GROUPS})
        cells["usage"]={k:orig.get("usage",{}).get(k,0)+extra.get("usage",{}).get(k,0)
                       for k in ("input_tokens","output_tokens")}
        cells["recorded_timing"]={"original":orig.get("timing"),"additional":extra.get("timing"),
                                   "cpu_seconds_additional":extra.get("cpu_seconds")}
        if name in ("qwen4","qwen8","coder30","qwen32"):
            batch_rows=read(RUN/name/"history-timing.json")["batches"]
            cells["recorded_timing"]["additional_gpu_batch_seconds"]=sum(b["seconds"] for b in batch_rows)
        methods[name]=cells
    OUT.mkdir(parents=True,exist_ok=True)
    summary=dict(commits=50,candidates=candidate_count,confirmed=76,latest_criterion="Latest four per project",
                 methods=methods)
    render_figures(summary, OUT)
    (OUT/"all-methods.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    lines=["# 누적 50커밋 평가","",f"후보 {candidate_count:,}개 · 확인된 관련 mutant 76개 · 9가지 방법","",
           "![누적 검토 예산별 Recall](recall.png)","",
           "| 방법 | Recall@5 | @10 | @20 | @50 | 입력 / 출력 토큰 |",
           "|---|---:|---:|---:|---:|---:|"]
    for name,label in LABELS.items():
        row=methods[name]
        vals=" | ".join(f"{row['combined']['recall'][k]*100:.1f}%" for k in K)
        t=row["usage"]
        lines.append(f"| {label} | {vals} | {t['input_tokens']:,} / {t['output_tokens']:,} |")
    lines.extend(["","오른쪽 패널은 각 프로젝트의 마지막 4커밋이다. XGBoost는 프로젝트별로 대상보다 "
                       "이전 커밋의 관측만 사용한다. 직접 순위에는 전후 ±24줄을 사용했다. "
                       "XGBoost에 넣는 Sol·Qwen 특성에는 각각 변경 후 ±24줄·±6줄을 사용했다. "
                       "공유 커밋 요약은 직접 순위의 토큰에 포함하지 않았다.",
                  "Commons CSV의 확인 양성은 2개이므로 후보 하나가 Recall을 50%p 바꾼다. "
                       "순위와 실행 시간은 세부 지표 JSON에 저장했다.",
                  "", "## 프로젝트별 그림","",
                  *[f"- [{title}]({filename})" for _,title,filename in GROUPS],
                  "", "[방법·프로젝트별 세부 지표와 실행 기록](all-methods.json)"])
    (OUT/"README.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-figures", type=Path, metavar="ALL_METHODS_JSON")
    args = parser.parse_args()
    if args.refresh_figures:
        render_figures(read(args.refresh_figures), args.refresh_figures.parent)
    else:
        main()
