"""Publish the new-project result and combined 50-commit recall curves."""
import json
from pathlib import Path

from display_names import SOL_LOW

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

REPO = Path(__file__).resolve().parents[3]
RUN = REPO/".local/datasets/mutation-selection/commons-cli-expansion"
OUT = RUN/"report"
LABELS = {"distance": "Change-line distance", "sol": f"{SOL_LOW} paired ±24",
          "qwen8": "Qwen3-8B paired ±24"}
COLORS = {"distance": "#6F7D91", "sol": "#B64824", "qwen8": "#08776E"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ranks(rows):
    return [rank for row in rows for rank in row["positive_ranks"]]


def recall(pos, k):
    return sum(rank <= k for rank in pos)/len(pos) if pos else None


def main():
    raw = read(RUN/"results.json")
    cohort = read(RUN/"cohort.json")
    original = read(RUN.parent/"archive/full-cohort-evaluation/results.json")
    if raw["requested"] != len(cohort["cases"]):
        raise ValueError("Expansion plan changed")
    methods = {}
    for name in LABELS:
        new = raw["methods"][name]
        old = original["methods"][name]["all"]
        new_pos, old_pos = ranks(new["rows"]),ranks(old["rows"])
        combined = new_pos+old_pos
        usage = original["methods"][name].get("usage", {})
        new_usage = new.get("usage", {})
        tokens = {k: usage.get(k, 0) + new_usage.get(k, 0) for k in ("input_tokens", "output_tokens")}
        methods[name] = dict(expansion=new,
                             combined=dict(commits=old["cases"]+new["cases"], positives=len(combined), usage=tokens,
                                           recall=[recall(combined,k) for k in range(51)]))
    if len({m["expansion"]["positives"] for m in methods.values()}) != 1:
        raise ValueError("Method label denominators differ")
    positives = methods["sol"]["expansion"]["positives"]
    positive_commits = sum(bool(r["positive_ranks"]) for r in methods["sol"]["expansion"]["rows"])
    runtime = read(RUN/"qwen8/runtime.json")
    qwen_timing = read(RUN/"qwen8/history-timing.json")["batches"]
    sol_summary_seconds = 0
    shared = {"input_tokens":0,"output_tokens":0}
    for c in cohort["cases"]:
        r=read(RUN.parent/"sol-low-full-cohort-v1/answers/commit"/(c["post"]+".json"))
        sol_summary_seconds+=r["seconds"]
        for k in shared:
            shared[k]+=r["usage"][k]
    oracle=read(RUN/"oracle-timing.json")
    OUT.mkdir(parents=True,exist_ok=True)
    result = dict(cohort=cohort, completed_commits=raw["cohort"], requested_commits=raw["requested"], methods=methods, oracle=oracle, unknown=raw["unknown"],
                  confirmed=positives, confirmed_commits=positive_commits, qwen_runtime=runtime,
                  qwen_batch_seconds=sum(b["seconds"] for b in qwen_timing),
                  shared_summary_usage=shared, shared_summary_call_seconds_sum=sol_summary_seconds)
    if "qwen_all_completed" in raw:
        result["qwen_all_completed"]=raw["qwen_all_completed"]
    (OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

    totals = methods["sol"]["combined"]
    candidates = original["candidates"] + raw["candidates"]
    fig, ax = plt.subplots(figsize=(8.4, 4.9), dpi=170)
    fig.subplots_adjust(left=.12, right=.965, top=.77, bottom=.205)
    fig.text(.12, .94, "Recall by per-commit review budget", fontsize=17,
             fontweight="bold", color="#18253A")
    fig.text(.12, .875, f"{totals['commits']} commits  ·  {candidates:,} candidates  ·  "
             f"{totals['positives']} confirmed relevant mutants", fontsize=10, color="#536377")
    maximum = max(m["combined"]["recall"][-1] for m in methods.values())
    ax.set(xlim=(0,50), ylim=(0, min(1, maximum*1.12)), xticks=(0,5,10,20,30,40,50))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DFE5EC")
    ax.spines[["top","right"]].set_visible(False)
    ax.set_xlabel("Maximum candidates reviewed per commit (K)", fontsize=10)
    ax.set_ylabel("Recall of confirmed relevant mutants", fontsize=10)
    for (key,name), style in zip(LABELS.items(), ("--","-","-."), strict=True):
        ax.step(range(51), methods[key]["combined"]["recall"], where="post",
                label=name, color=COLORS[key], linestyle=style, linewidth=2.3)
    handles, names = ax.get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", bbox_to_anchor=(.54,.038),
               frameon=False, ncol=3, fontsize=9)
    fig.savefig(OUT/"recall.png", facecolor="white")

    lines = [f"# 누적 {totals['commits']}커밋 평가", "",
             f"후보 {candidates:,}개 중 관련성이 확인된 mutant {totals['positives']}개를 기준으로 "
             "커밋당 검토 예산별 Recall을 계산했다.", "",
             "![누적 검토 예산별 Recall](recall.png)", "",
             "| 방법 | Recall@5 | @10 | @20 | @50 | 입력 / 출력 토큰 |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, m in methods.items():
        c = m["combined"]
        values = " | ".join(f"{c['recall'][k]*100:.1f}%" for k in (5,10,20,50))
        cost = c["usage"]
        lines.append(f"| {LABELS[name]} | {values} | {cost['input_tokens']:,} / {cost['output_tokens']:,} |")
    lines.extend(["", "랭킹 토큰은 각 실행의 토크나이저 기준이며 공용 커밋 요약을 제외했다. "
                   "두 모델에 같은 전후 ±24줄 후보 입력을 사용했다. 누적 집계에는 이전 설정 선택에 "
                   "사용한 커밋도 포함된다. [세부 지표](results.json)"])
    (OUT/"README.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


if __name__=="__main__":
    main()
