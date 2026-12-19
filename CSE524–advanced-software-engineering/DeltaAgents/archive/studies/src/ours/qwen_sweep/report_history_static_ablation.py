"""Render the history-length and static feature-group ablations."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from display_names import SOL_LOW

OUT = Path(__file__).resolve().parents[3]/"docs/final-evaluation/history-static-ablation"
NAMES = {"static":"MuDelta 정적 일부", "qwen8":"Qwen3-8B + 정적", "sol":f"{SOL_LOW} + 정적"}
WIDTHS = {"1":"직전 1", "3":"직전 3", "5":"직전 5", "all":"전체 이전"}
GROUPS = {"full":"전체 정적 특성","no_ast":"AST 제거","no_mutation":"변이 구조 제거",
          "no_change":"diff·변경 위치 제거","no_change_neutral":"diff·변경 위치와 거리 동점 규칙 제거",
          "only_ast":"AST만","only_mutation":"변이 구조만","only_change":"diff·변경 위치만",
          "no_static":"정적 특성 제거","no_static_neutral":"정적 특성과 거리 동점 규칙 제거"}


def table(headers, rows):
    return "\n".join(["| "+" | ".join(headers)+" |","| "+" | ".join("---" for _ in headers)+" |",
                      *("| "+" | ".join(map(str,row))+" |" for row in rows)])


def recall(m,k):
    n=m["positives"]
    return f'{m["recall"][k]:.1%} ({m["hits"][str(k)]}/{n})' if n else "—"


def macro(m,k):
    value=m["macro"][str(k)]
    return f"{value:.1%}" if value is not None else "—"


def row_stats(m):
    return [recall(m,20),recall(m,50),macro(m,20),macro(m,50)]


def plot(results):
    metrics=results["metrics"]
    names=("Static only","Qwen3-8B + static",f"{SOL_LOW} + static")
    colors=("#3D566F","#08776E","#B44326")
    fig, axes=plt.subplots(1,2,figsize=(11.7,4.7),dpi=160,sharey=True)
    fig.subplots_adjust(left=.09,right=.975,top=.75,bottom=.23,wspace=.17)
    fig.text(.09,.94,"How much commit history helps?",fontsize=20,fontweight="bold",color="#18253A")
    fig.text(.09,.87,"Fixed chronological XGBoost · 50 commits · 76 confirmed mutants",fontsize=11,color="#506077")
    for ax,k in zip(axes,(20,50),strict=True):
        for (key,label,color) in zip(NAMES,names,colors,strict=True):
            ax.plot(range(4),[metrics[f"{key}/full/{w}"]["all"]["recall"][k] for w in WIDTHS],
                    marker="o",label=label,linewidth=2,color=color)
        ax.axhline(metrics["distance"]["all"]["recall"][k],color="#8B97A6",linestyle=":",label="Change-line distance")
        ax.set(ylim=(0,.8),xticks=range(4),xticklabels=("1","3","5","All"),xlabel="Maximum preceding commits")
        ax.set_title(f"Recall@{k}",loc="left",fontweight="bold")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y",color="#E0E6EE")
        ax.set_axisbelow(True)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Recall")
    handles, labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.52,.04),ncol=4,frameon=False,fontsize=9)
    fig.savefig(OUT/"history.png",facecolor="white")
    plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(11.7,4.6),dpi=160,sharey=True)
    fig.subplots_adjust(left=.085,right=.975,top=.76,bottom=.25,wspace=.15)
    fig.text(.085,.94,"What each static feature group contributes",fontsize=20,fontweight="bold",color="#18253A")
    fig.text(.085,.87,"Change after removing one group · all preceding commits · 50 evaluated commits",fontsize=11,color="#506077")
    variants=("no_ast","no_mutation","no_change")
    for ax,k in zip(axes,(20,50),strict=True):
        for ix,(key,label,color) in enumerate(zip(NAMES,names,colors,strict=True)):
            base=metrics[f"{key}/full/all"]["all"]["recall"][k]
            values=[100*(metrics[f"{key}/{v}/all"]["all"]["recall"][k]-base) for v in variants]
            ax.bar([j+(ix-1)*.23 for j in range(3)],values,width=.2,label=label,color=color)
        ax.axhline(0,color="#4F5E6F",linewidth=.9)
        ax.set(xticks=range(3),xticklabels=("AST","Mutation structure","Diff/change"))
        ax.set_title(f"Recall@{k}",loc="left",fontweight="bold")
        ax.grid(axis="y",color="#E0E6EE")
        ax.set_axisbelow(True)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Change in Recall (percentage points)")
    h,l=axes[0].get_legend_handles_labels()
    fig.legend(h,l,loc="lower center",bbox_to_anchor=(.52,.05),ncol=3,frameon=False,fontsize=9)
    fig.savefig(OUT/"static-groups.png",facecolor="white")
    plt.close(fig)


def main():
    obj=json.loads((OUT/"results.json").read_text())
    r=obj["metrics"]
    fresh=obj["fresh"]
    intro="누적 50커밋 · 후보 4,007개 · 확인 양성 76개. 기존 50커밋의 의미 특성은 캐시 재사용."
    if fresh:
        intro += (f" 처음 평가한 Commons CLI는 계획 {fresh['requested']}커밋 중 두 모델과 실행 라벨이 모두 "
                  f"있는 {fresh['matched']}커밋 사용.")
    lines=["# 이전 기록과 정적 특성 Ablation","",intro,"",
           "## 이전 커밋을 얼마나 써야 할까?","",
           "깊이 6, 최대 100트리, patience 50, min_child_weight 1 고정. 같은 프로젝트의 대상보다 이른 커밋만 사용. "
           "두 클래스가 없는 학습 창은 변경 줄 거리로 순위 산출.","",
           "![이전 커밋 수와 Recall](history.png)",""]
    header=["방법","이전 커밋 범위","R@20","R@50","커밋 평균 R@20","커밋 평균 R@50","학습 적용"]
    if fresh:
        header += ["처음 본 CLI R@20","R@50"]
    def fresh_stats(key):
        return [recall(fresh["metrics"][key]["prequential"],k) for k in (20,50)] if fresh else []
    rows=[["변경 줄 거리","없음",*row_stats(r["distance"]["all"]),0,*fresh_stats("distance")]]
    for key,name in NAMES.items():
        for w,label in WIDTHS.items():
            namekey=f"{key}/full/{w}"
            m=r[namekey]["all"]
            rows.append([name,label,*row_stats(m),f'{m["trained"]}/50',*fresh_stats(namekey)])
    lines += [table(header,rows),"","## 어떤 정적 신호가 기여했나?","",
              "전체 이전 커밋을 사용하고 특성 묶음을 바꿔 비교. AST, 변이 구조와 연산자, diff·변경 위치 세 그룹을 각각 제거하거나 "
              "단독 사용. 기본 비교에서는 거리 동점 규칙을 통제하고, 추가 대조군은 이 규칙도 제거. 거리 대체는 학습 불가 시 동일 적용.","",
              "![정적 특성 그룹 제거와 Recall 변화](static-groups.png)",""]
    rows=[]
    for variant,label in GROUPS.items():
        vals=[]
        for key in NAMES:
            m=r.get(f"{key}/{variant}/all")
            vals.append(" / ".join(recall(m["all"],k) for k in (20,50)) if m else "—")
        if fresh:
            for key in ("qwen8","sol"):
                method=f"{key}/{variant}/all"
                vals.append(" / ".join(fresh_stats(method)) if method in fresh["metrics"] else "—")
        rows.append([label,*vals])
    headers=["정적 특성 조건","정적만 R@20 / R@50","Qwen3-8B R@20 / R@50",f"{SOL_LOW} R@20 / R@50"]
    if fresh:
        headers += ["처음 본 CLI · Qwen R@20 / R@50","처음 본 CLI · GPT R@20 / R@50"]
    lines += [table(headers,rows),"","## 양성이 몰린 Coreutils 커밋의 영향","",
              "전체 76개 중 39개가 한 커밋에 집중. 해당 커밋을 채점에서만 뺀 조건과 이후 학습에서도 뺀 조건을 함께 비교.",""]
    sensitivity=[]
    for key,label in NAMES.items():
        m=r[f"{key}/full/all"]
        sensitivity.append([label,*[recall(m[w],k) for w in ("all","exclude_target","exclude_target_and_training") for k in (20,50)]])
    lines += [table(["방법","전체 R@20","R@50","채점 제외 R@20","R@50","채점·학습 제외 R@20","R@50"],sensitivity),""]
    if fresh:
        rows=[]
        for key,label in NAMES.items():
            m=fresh["metrics"][f"{key}/full/all"]
            rows.append([label,*[recall(m[mode],k) for mode in ("frozen_legacy","prequential") for k in (20,50)],
                         m["frozen_legacy"]["trained"],m["prequential"]["trained"]])
        lines += ["## 처음 본 Commons CLI 평가","",
                  f"{fresh['matched']}커밋 · 후보 {fresh['metrics']['distance']['prequential']['candidates']:,}개 · 확인 양성 "
                  f"{fresh['metrics']['distance']['prequential']['positives']}개. 이전 CLI-25–40에 포함되지 않은 활성 Defects4J 사례로 구성.","",
                  "기존 데이터만 쓰는 고정 조건과 앞선 새 커밋의 라벨을 순차적으로 열어 쓰는 조건을 비교. "
                  "새 커밋의 현재·미래 라벨은 순위 생성에서 사용하지 않음.","",
                  table(["방법","고정 R@20","고정 R@50","순차 R@20","순차 R@50","고정 학습 적용","순차 학습 적용"],rows),"",
                  ("두 모델·실행 라벨 중 하나가 미완인 사례 "+", ".join(fresh["unmatched"])+"." if fresh["unmatched"] else
                   "동결한 22개 대상 전체의 두 모델과 실행 라벨을 확보."),"",
                  "새 표본에서 확인 양성이 0개인 경우에는 Recall을 계산할 수 없어 대시로 표시.",""]
        costs=[]
        for key,label in (("qwen8","Qwen3-8B"),("sol",SOL_LOW)):
            c=fresh["usage"][key]
            seconds=fresh.get("extraction_timing",{}).get(key,{}).get("seconds")
            costs.append([label,c.get("requests","—"),f"{c['input_tokens']:,}",f"{c['output_tokens']:,}",
                          f"{seconds:.1f}초" if seconds is not None else "—"])
        lines += [table(["처음 본 CLI 의미 특성 추출","요청","입력 토큰","출력 토큰","실행 경과"],costs),""]
    else:
        lines += ["## 처음 본 Commons CLI 평가","",
                  "기존 CLI-25–40과 겹치지 않는 후보를 동결하고 두 모델의 특성 추출과 실행 라벨 생성을 진행 중.",""]
    lines += ["[전체 교차 조건, 커밋별 순위와 학습 이력](results.json)",""]
    plot(obj)
    (OUT/"README.md").write_text("\n".join(lines),encoding="utf-8")
    print(OUT/"README.md")


if __name__=="__main__":
    main()
