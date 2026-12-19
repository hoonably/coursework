"""Summarize the capped verification ablation and its measured union cost."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from display_names import SOL_LOW

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "docs/final-evaluation/ensemble-verification"
MODEL_LABELS = {"sol":SOL_LOW,"qwen8":"Qwen3-8B"}
POLICY_LABELS = {"low":"낮은 불확실성", "high":"높은 불확실성",
                 "frontier":"Top-20 경계", "random":"무작위"}


def table(headers, rows):
    return "\n".join(["| "+" | ".join(headers)+" |","| "+" | ".join(["---"]*len(headers))+" |",
                      *("| "+" | ".join(map(str,row))+" |" for row in rows)])


def format_hits(metrics,k=20):
    recall = metrics["recall"][k]
    return f"{recall:.1%} ({round(recall*metrics['positives'])}/{metrics['positives']})"


def plot(results):
    metrics = results["methods"]
    fig, axes = plt.subplots(1,2,figsize=(11.7,5),dpi=160,sharey=True)
    fig.subplots_adjust(left=.083,right=.97,top=.77,bottom=.23,wspace=.16)
    fig.text(.083,.94,"Capped verification near the Top-20 boundary",fontsize=20,
             fontweight="bold",color="#17253A")
    fig.text(.083,.88,"Chronological static XGBoost ensemble · at most four candidates per policy and commit",
             fontsize=10.5,color="#506077")
    colors = {"low":"#268370","high":"#B34326","frontier":"#30669E","random":"#8260A0"}
    for ax, (model,label) in zip(axes,MODEL_LABELS.items(),strict=True):
        keys = [("ensemble","Ensemble","#4B596B","-")]
        direct = model+"_direct"
        keys.append((direct,"Full direct ranking","#7D8796",":"))
        for p in POLICY_LABELS:
            if model+"_"+p in metrics:
                keys.append((model+"_"+p,p.title(),colors[p],"--"))
        for key,text,color,style in keys:
            ax.step(range(51),metrics[key]["all"]["recall"],where="post",label=text,
                    color=color,linestyle=style,linewidth=2 if key in ("ensemble",direct) else 1.45)
        ax.axvline(20, color="#A9B3C0",linewidth=1)
        ax.set(xlim=(0,50),ylim=(0,.82),xlabel="Candidates reviewed per commit (K)",
               xticks=(0,5,10,20,30,40,50))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y",color="#DFE5ED")
        ax.set_axisbelow(True)
        ax.spines[["top","right"]].set_visible(False)
        ax.set_title(label,loc="left",fontweight="bold")
    axes[0].set_ylabel("Recall of confirmed relevant mutants")
    h,l = axes[0].get_legend_handles_labels()
    fig.legend(h,l,ncol=3,frameon=False,loc="lower center",bbox_to_anchor=(.52,.045))
    fig.savefig(OUT/"recall.png",facecolor="white")
    plt.close(fig)


def main():
    data = json.loads((OUT/"results.json").read_text())
    original = json.loads((OUT.parent/"all-methods.json").read_text())["methods"]
    metrics = data["methods"]
    baselines = {
        "distance":"변경 줄 거리","single":"MuDelta 정적 일부 · 단일 XGBoost",
        "homogeneous":"동질 16개 앙상블","ensemble":"다양성 16개 앙상블",
        "sol_direct":f"{SOL_LOW} 전체 직접 순위","qwen8_direct":"Qwen3-8B 전체 직접 순위",
    }
    rows = [[title,format_hits(metrics[key]["all"],10),format_hits(metrics[key]["all"]),
             format_hits(metrics[key]["all"],50),format_hits(metrics[key]["latest"])]
            for key,title in baselines.items()]
    lines = [
        "# XGBoost 앙상블과 제한된 LLM 검증", "",
        f"50커밋 · 후보 4,007개 · 확인 양성 76개. 검증 가능 {data['eligible_commits']}커밋 "
        f"· 확인 양성 {data['eligible_positives']}개.", "",
        "## 앙상블만 사용한 순위", "",
        table(["방법","전체 R@10","전체 R@20","전체 R@50","최근 12 R@20"],rows), "",
        f"다양성 앙상블의 서로 다른 순위는 16개 중 중앙값 {data['distinct_member_median']:g}개, "
        f"모델 쌍의 Top-20 집합 평균 Jaccard는 {data['top20_jaccard_mean']:.2f}. "
        f"동질 대조군에서는 16개 순위가 모두 일치. {data['untrained_commits']}커밋은 이전 라벨에 두 클래스가 모이지 않아 "
        "변경 줄 거리로 순위 산출.", "",
        "## 같은 검증 수로 고른 네 정책", "",
        "모든 정책이 Top-20 경계 양쪽에서 같은 수를 선택. 커밋당 최대 4개, 32개 미만에서는 생략. "
        "선택한 슬롯 안에서만 순위 교체. 검증은 모델의 코드 근거 등급으로 수행.", "",
        "확신 있는 교체는 기존 Top-20 후보의 등급이 0–1이고 경계 밖 후보의 등급이 3–4일 때만 허용.", "",
    ]
    rows = []
    for model,label in MODEL_LABELS.items():
        for p,title in POLICY_LABELS.items():
            m = model+"_"+p
            if m not in metrics:
                continue
            change = data["changes"][m]
            rows.append([label,title,format_hits(metrics[m]["all"]),format_hits(metrics[m]["latest"]),
                         format_hits(metrics[m]["eligible"]),
                         f"+{change['positive_promoted']} / −{change['positive_demoted']}",
                         format_hits(metrics[m+"_strong"]["all"])])
    lines.extend([
        table(["모델","검증 대상","전체 R@20","최근 12 R@20","검증 가능 커밋 R@20",
               "양성 승격 / 강등","확신 있는 교체 R@20"],rows), "",
        "![검토 예산별 Recall](recall.png)", "",
        "## 정답을 알아도 얼마나 더 찾을 수 있었나", "",
        "검증 후보와 슬롯을 모두 고정한 뒤 확인 양성 라벨로 계산한 상한.", "",
        table(["검증 후보","Top-20 안 양성","Top-20 밖 양성","가능한 순증가 최대"],
              [[POLICY_LABELS.get(p,{"union":"네 정책의 합집합","window":"경계 전체 창"}.get(p)),
                d["positive_inside"],d["positive_outside"],d["max_gain"]]
               for p,d in data["oracle_headroom"].items()]), "",
        "## 실제 호출과 비용", "",
        "정책 후보가 겹치면 한 번만 등급을 매겼다. 아래 시간과 토큰은 네 정책의 합집합을 실제로 실행한 비용. "
        "개별 정책만 재실행한 비용은 포함하지 않았다.", "",
    ])
    rows = []
    for model,label in MODEL_LABELS.items():
        if model not in data["costs"]:
            continue
        cost = data["costs"][model]
        full = original[model]["usage"]["input_tokens"]
        rows.append([label,next(iter(cost["per_policy"].values())),cost["union_candidates"],cost["calls"],
                     f"{cost['input_tokens']:,}",f"{cost['output_tokens']:,}",f"{cost['input_tokens']/full:.1%}",
                     f"{cost['timing'].get('elapsed_seconds',0):.1f}초"])
    lines.extend([
        table(["모델","정책당 후보","실제 평가 후보","요청","입력 토큰","출력 토큰",
               "기존 전체 직접 순위 대비 입력량","실행 시간"],rows), "",
        "후보 검증은 경계 근처에 제한되어 R@5·R@50은 검증 여부에 따라 변하지 않는 설계. "
        "같은 50커밋의 후속 진단이며, 검증 정책의 일반화는 새 커밋에서 확인 필요.", "",
        "## 실험 설계", "",
        "- 같은 프로젝트에서 날짜가 더 이른 커밋만 사용. 앙상블 입력은 MuDelta에서 이식한 정적 특성 일부.",
        "- 멤버 16개에 커밋 단위 복원추출, 행 85%·열 72% 표본화, 서로 다른 난수 시드 적용. "
        "라벨 두 클래스가 남지 않는 표본은 전체 과거 학습으로 복구.",
        "- 순위의 평균으로 기본 순위 결정. 변이별 순위의 표준편차로 불확실성 측정.",
        "- 모델에는 블라인드 ID, 변경 전후 원본 코드 창, 기존 커밋 메시지·diff만 전달. 학습 점수, 정책, "
        "검증 전 순위와 테스트 정답은 모델 입력에서 제외.",
        "- 두 모델은 같은 후보 합집합과 등급 기준 사용. 합집합은 커밋당 최대 16개이면서 전체 후보의 25% 이내.", "",
        "[세부 지표와 실행 비용](results.json)", "",
    ])
    plot(data)
    (OUT/"README.md").write_text("\n".join(lines))


if __name__=="__main__":
    main()
