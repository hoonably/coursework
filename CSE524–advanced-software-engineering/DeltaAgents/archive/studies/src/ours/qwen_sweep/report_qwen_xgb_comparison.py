"""Publish the cumulative Qwen-only comparison once all new models finish."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

REPO=Path(__file__).resolve().parents[3]
DOCS=REPO/"docs/final-evaluation"
RUN=REPO/".local/datasets/mutation-selection/qwen-xgb-50"
MODELS=(("qwen4","Qwen3-4B","#678341"),("qwen8","Qwen3-8B","#08776E"),
        ("coder30","Qwen3-Coder-30B-A3B","#8860A8"),("qwen32","Qwen3-32B","#3566AA"))
BUDGETS=(5,10,20,50)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    prior=read(DOCS/"all-methods.json")
    completion=read(RUN/"completion.json")
    if not completion["complete"]:
        raise ValueError("Qwen feature extraction or evaluation incomplete")
    data={}
    for model,label,_ in MODELS:
        row=prior["methods"][model]
        data[f"{model}_direct"]=dict(mode="Direct ranking",label=label,usage=row["usage"],
                                     recall=row["combined"]["recall"],timing=row["recorded_timing"])
        if model=="qwen8":
            row=prior["methods"]["qwen_xgb"]
            result=dict(usage=row["usage"],recall=row["combined"]["recall"],timing=row["recorded_timing"])
        else:
            row=read(RUN/model/"score.json")
            assert (row["cases"],row["positives"])==(50,76)
            result=dict(row,timing=read(RUN/model/"timing.json"),runtime=read(RUN/model/"runtime.json"))
        data[f"{model}_xgb"]=dict(mode="+ XGBoost",label=label,**result)
    fig,axes=plt.subplots(1,2,figsize=(11.4,5),dpi=170,sharey=True)
    fig.subplots_adjust(left=.088,right=.975,top=.785,bottom=.215,wspace=.15)
    fig.text(.088,.94,"Qwen recall by per-commit review budget",fontsize=18,fontweight="bold",color="#18253A")
    fig.text(.088,.88,"50 commits  ·  4,007 candidates  ·  76 confirmed relevant mutants",fontsize=10.5,color="#526176")
    for ax,title,tag in zip(axes,("Direct ranking · paired ±24 lines","XGBoost · semantic features from ±6 lines"),
                            ("direct","xgb"),strict=True):
        ax.set_title(title,loc="left",fontsize=11,fontweight="bold")
        ax.set(xlim=(0,50),ylim=(0,.73),xticks=(0,5,10,20,30,40,50))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#DFE5EC")
        ax.spines[["top","right"]].set_visible(False)
        ax.set_xlabel("Maximum candidates reviewed per commit (K)",fontsize=9.5)
        for (model,label,color),style in zip(MODELS,("--","-","-.",":"),strict=True):
            curve=data[f"{model}_{tag}"]["recall"]
            ax.step(range(51),curve,where="post",label=label,color=color,linestyle=style,linewidth=2.1)
    axes[0].set_ylabel("Recall of confirmed relevant mutants",fontsize=9.5)
    h,l=axes[0].get_legend_handles_labels()
    fig.legend(h,l,loc="lower center",bbox_to_anchor=(.51,.055),ncol=4,frameon=False,fontsize=9.1)
    fig.savefig(DOCS/"recall-qwen.png",facecolor="white")
    plt.close(fig)
    lines=["# Qwen 누적 50커밋 비교","","![Qwen Recall](recall-qwen.png)","",
           "| 모델 | 방식 | Recall@5 | @10 | @20 | @50 | 입력 / 출력 토큰 |",
           "|---|---|---:|---:|---:|---:|---:|"]
    for item in data.values():
        vals=" | ".join(f"{100*item['recall'][k]:.1f}%" for k in BUDGETS)
        u=item["usage"]
        lines.append(f"| {item['label']} | {item['mode']} | {vals} | {u['input_tokens']:,} / {u['output_tokens']:,} |")
    lines.extend(["","XGBoost는 동일 프로젝트에서 대상보다 앞선 커밋의 라벨만 사용한다.",
                  "특성 추출과 채점 시간은 JSON에 저장했다. [세부 결과](qwen-xgboost-results.json)"])
    (DOCS/"qwen-xgboost.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    (DOCS/"qwen-xgboost-results.json").write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
