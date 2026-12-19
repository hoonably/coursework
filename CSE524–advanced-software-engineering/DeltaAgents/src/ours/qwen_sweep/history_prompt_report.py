"""Report and independently replay the sealed history-prompt comparison."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import history_prompt_study as study


STAGES = ("development", "final-qwen", "final-sol")
BASELINES = ("random", "distance", "parent_kills", "ensemble")
LABELS = {"random": "무작위 기대값", "distance": "변경 줄 거리", "parent_kills": "부모 kill 수",
          "ensemble": "MuDelta 정적 특성 일부 · XGBoost 앙상블", "code": "코드", "rip_code": "RIP + 코드",
          "parent": "부모 관측", "rip_parent": "RIP + 부모 관측", "prose": "RIP + 부모 + 과거 요약",
          "retrieved": "RIP + 부모 + 유사 후보 이력"}
STAGE_LABELS = {"development": "개발 · Qwen3-8B", "final-qwen": "최종 · Qwen3-8B",
                "final-sol": "최종 · GPT-6.2 Sol (Low)"}


def name(arm):
    if arm in BASELINES:
        return LABELS[arm]
    scope, cond = arm.split("/")
    return ("전체 " if scope == "full" else "후보군 ") + LABELS[cond]


def pct(n):
    return "—" if n is None else f"{n:.1%}"


def sha(value):
    return hashlib.sha256(study.pack(value).encode()).hexdigest()


def table(header, rows):
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in
                     [header, ["---"] * len(header), *rows])


def case_scores(pos, n, *, random=False):
    count = len(pos)
    if random:
        curve = [min(k, n) / n for k in range(1, 21)]
        hits = {str(k): curve[k-1] * count for k in (5, 10, 20)}
        aur = mean(curve) if count else None
    else:
        hits = {str(k): sum(r <= k for r in pos) for k in (5, 10, 20)}
        aur = study.macro({"case": pos}) if count else None
    return dict(positives=count, hits=hits, aur=aur, **({} if random else {"positive_ranks": pos}))


def aggregate(rows):
    positives = sum(r["positives"] for r in rows)
    hits = {k: sum(r["hits"][k] for r in rows) for k in ("5", "10", "20")}
    good = [r["aur"] for r in rows if r["aur"] is not None]
    return dict(commits=len(rows), positive_commits=len(good), positives=positives, hits=hits,
                recall={k: v/positives if positives else None for k, v in hits.items()},
                macro_aur20=mean(good) if good else None)


def ensemble_baseline(cases, truth):
    folder = study.ROOT / "docs/final-evaluation"
    ranks = study.read(folder / "ensemble-verification/results.json")["ranks"]
    keyed = study.read(folder / "history-static-ablation/results.json")["ranks"]["distance"]
    cohort = study.read(study.ROOT / "datasets/cohort-50/manifest.json")["cases"]
    selected = {}
    for meta, reference, distance, ensemble in zip(cohort, keyed, ranks["distance"], ranks["ensemble"], strict=True):
        uid = meta["post"]
        if (uid, meta["project"], meta["size"], distance) != (
            reference["post"], reference["project"], reference["candidates"], reference["positive_ranks"]
        ):
            raise ValueError(f"Ensemble and independently keyed distance publication disagree for {uid}")
        if uid in cases:
            order = cases[uid]["order"]
            if distance != [r for r,i in enumerate(order, 1) if i in truth[uid]] or len(ensemble) != len(distance):
                raise ValueError(f"Candidate universe or baseline mismatch for {uid}")
            selected[uid] = ensemble
    if selected.keys() != cases.keys():
        raise ValueError("Missing published ensemble commits")
    return selected


def stage_arms(stage, choice):
    if stage == "development":
        return ["full/" + a for a in study.DEV_ARMS]
    full = ["code", "rip_code", "rip_parent", choice]
    return ["full/" + a for a in full] + ["gate/" + a for a in ("code", "rip_parent", choice)]


def expected(stage, cases, choice):
    bundles = {}
    for uid, c in cases.items():
        for arm in stage_arms(stage, choice):
            scope, cond = arm.split("/")
            for index, ids in enumerate(study.chunks(c, scope)):
                key = f"{uid}/{scope}/{index:04}/{cond}"
                bundles[key] = ids
    return bundles


def archive_live(stage, rows, mapping):
    jobs = {j["key"]: j for j in (json.loads(line) for line in
            (study.WORK / (stage + "-jobs.jsonl")).read_text().splitlines())}
    if mapping.keys() != jobs.keys() or mapping.keys() != {r["key"] for r in rows}:
        raise ValueError("Input, mapping and receipt keys differ")
    reduced = []
    runtimes = {}
    fields = ("key", "answer", "signature", "input_tokens", "output_tokens", "cached_input_tokens", "calls",
              "seconds", "batch_started_unix", "batch_finished_unix", "batch_id", "batch_size", "batch_seconds",
              "cuda_visible_devices", "worker_pid", "worker_started_unix", "model_ready_unix",
              "prompt_sha256", "finish_reason", "recovered_from_local_audit")
    for row in sorted(rows, key=lambda r: r["key"]):
        j = jobs[row["key"]]
        runtime = row["runtime"]
        token = sha(runtime)
        runtimes[token] = runtime
        signature = sha([runtime, j["system"], j["prompt"], j["schema"]])
        if signature != row["signature"]:
            raise ValueError(f"Incorrect worker signature for {row['key']}")
        record = {k: row[k] for k in fields if k in row}
        if "usage" in row:
            record["usage"] = row["usage"]
        if row.get("attempts"):
            record["attempts"] = [{k: a[k] for k in ("status", "seconds", "usage") if k in a}
                                  for a in row["attempts"]]
        record.update(runtime_id=token, candidate_ids=mapping[row["key"]])
        reduced.append(record)
    discarded = []
    if stage == "final-sol":
        target = (study.WORK/(stage+"-receipts.jsonl")).resolve()
        log_id = hashlib.sha256(str(target).encode()).hexdigest()[:24]
        logdir = study.WORK.parent / "history-prompt-sol" / log_id
        successes = {r["key"]:r for r in reduced}
        for path in sorted(logdir.glob("*.json")):
            log = study.read(path)
            key = log["key"]
            if log.get("recovered_into_receipt"):
                if key not in successes:
                    raise ValueError(f"Recovered diagnostic lacks a successful receipt for {key}")
                continue
            if key not in successes:
                raise ValueError(f"Unexpected discarded Sol request {key}")
            finish = int(path.stem.rsplit("-",1)[1]) / 1e9
            ok = successes[key]
            if ok["batch_started_unix"] <= finish <= ok["batch_finished_unix"]:
                attempt = ok["attempts"][log["attempt"]-1]
                if attempt["status"] != "error" or attempt.get("usage",[]) != log.get("usage",[]):
                    raise ValueError(f"Retry accounting differs for {key}")
                continue
            discarded.append(dict(key=key, attempt=log["attempt"], finished_unix=finish,
                                  diagnostic_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                  usage=log.get("usage",[])))
    return dict(runtimes=runtimes, receipts=reduced, discarded_attempts=discarded)


def timer(rows):
    start = min(r["batch_started_unix"] for r in rows)
    finish = max(r["batch_finished_unix"] for r in rows)
    batches = {}
    workers = {}
    for r in rows:
        b = (r["batch_id"], r["batch_started_unix"])
        batches[b] = r["batch_seconds"]
        if "worker_started_unix" in r:
            key = (r["cuda_visible_devices"], r["worker_pid"], r["worker_started_unix"])
            workers[key] = r["model_ready_unix"] - r["worker_started_unix"]
    cold_start = min((w[2] for w in workers), default=start)
    return dict(start_unix=cold_start, first_request_unix=start, end_unix=finish,
                wall_with_cold_seconds=finish-cold_start, request_span_seconds=finish-start,
                summed_batch_or_session_seconds=sum(batches.values()), batches_or_sessions=len(batches),
                cold_sum_seconds=sum(workers.values()), cold_worker_seconds=[
                    dict(device=w[0], pid=w[1], started_unix=w[2], seconds=sec) for w, sec in sorted(workers.items())])


def costs(rows):
    failed = [a for r in rows for a in r.get("attempts", []) if a["status"] != "success"]
    billed = [u for a in failed for u in (a.get("usage") or [])]
    unknown = sum(not a.get("usage") for a in failed)
    return dict(requests=len(rows), calls=sum(r["calls"] for r in rows),
                input_tokens=sum(r["input_tokens"] for r in rows), output_tokens=sum(r["output_tokens"] for r in rows),
                cached_input_tokens=sum(r.get("cached_input_tokens", 0) for r in rows),
                seconds=sum(r["seconds"] for r in rows), failed_attempts_unknown_usage=unknown,
                reported_failed_input_tokens=sum(x.get("input_tokens", 0) for x in billed),
                reported_failed_output_tokens=sum(x.get("output_tokens", 0) for x in billed))


def paired(reference, arm):
    counts = Counter()
    for uid, row in arm.items():
        a, b = row["aur"], reference[uid]["aur"]
        counts["no_positive" if a is None else "win" if a > b else "loss" if a < b else "tie"] += 1
    return {k: counts[k] for k in ("win", "tie", "loss", "no_positive")}


def secondary_tiebreak(cases, truth, grades, scores, direct_cost):
    # The original distance/ID order is stable within equal grade and kill count.
    rows, ties = {}, {}
    for uid, c in cases.items():
        vals = grades["full/code"][uid]
        order = sorted(c["order"], key=lambda i: (-vals[i], -c["parent"][i]["killed"]))
        rows[uid] = case_scores([r for r,i in enumerate(order,1) if i in truth[uid]], len(order))
        counts = Counter(vals.values())
        ties[uid] = dict(distinct_grades=len(counts), tied_pairs=sum(math.comb(v,2) for v in counts.values()),
                         within_commit_pairs=math.comb(len(order),2))
    return dict(aggregate=aggregate(list(rows.values())), per_commit=rows, cost=direct_cost,
                additional_calls=0, additional_input_tokens=0, paired_vs_full=paired(scores["full/code"],rows),
                paired_vs_parent=paired(scores["parent_kills"],rows), ties=ties)


def examples(cases, truth, orders, arm, control):
    movements = []
    for uid, c in cases.items():
        before = {i: r for r,i in enumerate(orders[control][uid], 1)}
        for after, ident in enumerate(orders[arm][uid], 1):
            if ident not in truth[uid] or before[ident] == after:
                continue
            card = c["cards"][ident]
            movements.append(dict(delta=before[ident]-after, before=before[ident], after=after,
                                  post=uid, case=c["case"], project=c["project"], id=ident,
                                  file=card["file"], function=card["function"], original=card["original"],
                                  replacement=card["replacement"]))
    movements.sort(key=lambda r: (r["delta"], r["post"], r["id"]))
    return dict(control=control, method=arm,
                rise=movements[-1] if movements and movements[-1]["delta"] > 0 else None,
                fall=movements[0] if movements and movements[0]["delta"] < 0 else None)


def analyze(stage, cases, truth, choice, archive, ensemble):
    mapping = expected(stage, cases, choice)
    receipts = archive["receipts"]
    if len(receipts) != len(mapping) or {r["key"] for r in receipts} != mapping.keys():
        raise ValueError(f"Incomplete {stage}")
    by_arm = defaultdict(list)
    grades = defaultdict(lambda: defaultdict(dict))
    for r in receipts:
        key = r["key"]
        uid, scope, _, condition = key.split("/")
        arm = scope + "/" + condition
        ids, digits = mapping[key], r["answer"]["grades"]
        if ids != r["candidate_ids"] or len(digits) != len(ids) or set(digits) - set("01234"):
            raise ValueError(f"Grade or mapping mismatch for {key}")
        packet = study.pack(study.packet(cases[uid], ids, condition))
        schema = dict(type="object", properties={"grades": {"type":"string", "pattern":f"^[0-4]{{{len(ids)}}}$"}},
                      additionalProperties=False, required=["grades"])
        runtime = archive["runtimes"][r["runtime_id"]]
        if sha(runtime) != r["runtime_id"] or sha([runtime, study.instruction(condition), packet, schema]) != r["signature"]:
            raise ValueError(f"Frozen inputs do not reproduce model signature for {key}")
        if grades[arm][uid].keys() & set(ids):
            raise ValueError(f"Duplicate candidate in {key}")
        grades[arm][uid].update(zip(ids, map(int, digits), strict=True))
        by_arm[arm].append(r)
    orders = defaultdict(dict)
    scores = defaultdict(dict)
    cohort = {}
    for uid, c in cases.items():
        ids = c["order"]
        gate = study.shortlist(c)
        pos = truth[uid]
        porder = study.parent_order(c)
        orders["distance"][uid] = ids
        orders["parent_kills"][uid] = porder
        scores["random"][uid] = case_scores(list(pos), len(ids), random=True)
        scores["ensemble"][uid] = case_scores(ensemble[uid], len(ids))
        support = list(c["retrieved"].values())
        cohort[uid] = dict(project=c["project"], case=c["case"], date=c["date"], candidates=len(ids),
                           positives=len(pos), pool=len(gate), pool_positives=len(set(gate) & pos),
                           pool_oracle_ranks=list(range(1,1+len(set(gate)&pos))) +
                               [r for r,i in enumerate(porder,1) if r>len(gate) and i in pos],
                           history_matches=dict(Counter(r["match"] for r in support)),
                           sites_with_prior_witness=sum(r["sites_with_witness"]>0 for r in support),
                           positive_sites_with_prior_witness=sum(c["retrieved"][i]["sites_with_witness"]>0 for i in pos),
                           positive_history_matches=dict(Counter(c["retrieved"][i]["match"] for i in pos)))
        for arm in stage_arms(stage, choice):
            vals = grades[arm][uid]
            gated = arm.startswith("gate/")
            if vals.keys() != set(gate if gated else ids):
                raise ValueError(f"Scored sites do not match scope for {uid}/{arm}")
            order = sorted((i for i in ids if i in vals), key=lambda i: -vals[i])
            if gated:
                order.extend(i for i in porder if i not in vals)
            orders[arm][uid] = order
        for arm, subset in orders.items():
            scores[arm][uid] = case_scores([r for r,i in enumerate(subset[uid], 1) if i in pos], len(ids))
    summaries = {}
    projects = sorted({c["project"] for c in cases.values()})
    for arm in (*BASELINES, *stage_arms(stage, choice)):
        record = scores[arm]
        summaries[arm] = dict(aggregate=aggregate(list(record.values())), per_commit=record,
                per_project={p: aggregate([r for uid,r in record.items() if cases[uid]["project"] == p]) for p in projects},
                cost=costs(by_arm[arm]), paired_vs_direct=paired(scores["full/code"],record),
                paired_vs_parent=paired(scores["parent_kills"],record))
    arm = ("full/" if stage == "development" else "gate/") + choice
    control = arm.rsplit("/",1)[0] + "/rip_parent"
    direct = summaries["full/code"]
    parent = summaries["parent_kills"]
    decisions = {}
    if stage != "development":
        for method in stage_arms(stage, choice):
            if not method.startswith("gate/"):
                continue
            s = summaries[method]
            saved = 1 - s["cost"]["input_tokens"] / direct["cost"]["input_tokens"]
            aur = s["aggregate"]["macro_aur20"]
            better_direct = aur > direct["aggregate"]["macro_aur20"]
            better_parent = aur > parent["aggregate"]["macro_aur20"]
            decisions[method] = dict(saved=saved, beats_direct=better_direct, beats_parent=better_parent,
                                     passes=saved>=.25 and better_direct and better_parent)
    scope_comparisons = {}
    for scope in ("full","gate"):
        prefix = scope+"/"
        if prefix+choice in scores and prefix+"rip_parent" in scores:
            a, b = prefix+choice, prefix+"rip_parent"
            scope_comparisons[scope] = dict(paired=paired(scores[b],scores[a]),
                                            examples=examples(cases,truth,orders,a,b))
    failed_in_receipts = [a for r in receipts for a in r.get("attempts", []) if a["status"]!="success"]
    failed = failed_in_receipts + archive.get("discarded_attempts", [])
    known = [u for a in failed for u in (a.get("usage") or [])]
    discarded = dict(attempts=len(failed), within_successful_retries=len(failed_in_receipts),
                     outside_successful_retries=len(archive.get("discarded_attempts", [])),
                     attempts_unknown_usage=sum(not a.get("usage") for a in failed),
                     input_tokens=sum(u.get("input_tokens",0) for u in known),
                     output_tokens=sum(u.get("output_tokens",0) for u in known),
                     cached_input_tokens=sum(u.get("cached_input_tokens",0) for u in known),
                     reasoning_output_tokens=sum(u.get("reasoning_output_tokens",0) for u in known))
    pool_bound = aggregate([case_scores(c["pool_oracle_ranks"], c["candidates"]) for c in cohort.values()])
    secondary = secondary_tiebreak(cases,truth,grades,scores,direct["cost"]) if stage!="development" else None
    return dict(arms=summaries, cohort=cohort, selection=decisions, discarded_attempt_cost=discarded,
                within_scope_history=scope_comparisons, pool_oracle=pool_bound, secondary_parent_tiebreak=secondary,
                paired_history_vs_matched_parent=paired(scores[control], scores[arm]),
                history_movement=examples(cases, truth, orders, arm, control),
                gated_vs_full_movement=examples(cases,truth,orders,arm,"full/code"),
                timing=timer(receipts))


def plot(result, figure_output=None):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    palette = {"code": "#555c66", "rip_code": "#a8660d", "rip_parent": "#0072b2",
               result["choice"]: "#a44076"}
    references = (("parent_kills", "--", "#505c61", "Parent kills"),
                  ("distance", ":", "#606c78", "Change-line distance"),
                  ("ensemble", "-.", "#354c46", "Static ensemble (trained)"))
    fig, axes = plt.subplots(1,2,figsize=(9.2,4.45),sharex=True,sharey=True, layout="constrained")
    for ax, stage, title in zip(axes, STAGES[1:], ("Qwen3-8B", "GPT-6.2 Sol (Low)"), strict=True):
        arms = result["stages"][stage]["arms"]
        cost = arms["full/code"]["cost"]["input_tokens"]
        for method, rec in arms.items():
            if method in BASELINES:
                continue
            scope, cond = method.split("/")
            ax.scatter(100*rec["cost"]["input_tokens"]/cost,100*rec["aggregate"]["macro_aur20"],
                       marker="o" if scope=="full" else "s", s=115 if cond=="code" else 62,
                       color=palette[cond], edgecolor="white", linewidth=.7, zorder=4)
        for arm, linestyle, color, _ in references:
            ax.axhline(100*arms[arm]["aggregate"]["macro_aur20"], linestyle=linestyle,color=color,lw=1.0)
        ax.axvline(75,linestyle=":",color="#84929b",lw=1)
        ax.set(title=title,xlabel="Input tokens (% of code-only, full pool)",xlim=(0,None),ylim=(0,None))
        ax.grid(axis="y",lw=.5,alpha=.25)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Mean recall over ranks 1–20 (%)")
    labels = {"code":"Code", "rip_code":"RIP + code", "rip_parent":"RIP + parent",result["choice"]:"RIP + parent + history"}
    items = [Line2D([],[],color=color,lw=2.5,label=labels[a]) for a,color in palette.items()]
    items += [Line2D([],[],color="#6c757d",linestyle="",marker=m,label=s)
              for m,s in (("o","Full pool"),("s","Shortlist"))]
    items.extend(Line2D([],[],color=color,ls=style,label=label) for _,style,color,label in references)
    fig.legend(handles=items,loc="outside lower center",ncol=3,frameon=False,fontsize=8.5)
    outputs = [figure_output] if figure_output else [study.REPORT/("cost-recall."+fmt) for fmt in ("pdf","png")]
    for path in outputs:
        fig.savefig(path,dpi=200,bbox_inches="tight")
    plt.close(fig)


def wtl(counts):
    return "/".join(str(counts[k]) for k in ("win","tie","loss"))


def changes_lines(ex):
    result = []
    for label,key in (("최대 상승","rise"),("최대 하락","fall")):
        row = ex[key]
        if row:
            result.append(f"{label}은 {row['project']} {row['case']}의 `{row['file']}` "
                          f"`{row['function']}`(`{row['original']} → {row['replacement']}`)에서 "
                          f"{row['before']}위 → {row['after']}위였다.")
        else:
            result.append(f"{label}에 해당하는 확인 양성 후보는 없었다.")
    return " ".join(result)


def markdown(result):
    choice = result["choice"]
    lines = ["# 과거 실행 이력을 이용한 변이 후보 순위", "",
             "세 프로젝트의 날짜순 최근 8커밋씩을 반으로 나눴다. 개발 12커밋에서 과거 이력 표현을 선택했고, "
             "그 다음 12커밋에서 고정 비교했다. 두 구간 모두 이전 연구에서 이미 관찰한 회고적 표본이다.", "",
             "RIP는 같은 입력이 변이 위치에 도달하는지, 변이가 국소 상태를 바꾸는지, 그 차이가 패치에 따라 "
             "관측 가능한 결과까지 전파되는지를 묻는다. 목표는 확인된 변경 관련 변이를 먼저 찾는 것이다.", "",
             "## 최종 판단", ""]
    sol = result["stages"]["final-sol"]["arms"]
    direct, rip, parent, history = [sol["full/"+method] for method in ("code", "rip_code", "rip_parent", choice)]
    lines += [f"GPT-6.2 Sol (Low)에서 코드만 주면 평균 Recall@1–20은 {pct(direct['aggregate']['macro_aur20'])}, "
              f"같은 코드에 RIP 질문만 붙이면 {pct(rip['aggregate']['macro_aur20'])}였다. "
              f"이때 상위 20개 적중은 {direct['aggregate']['hits']['20']}개에서 {rip['aggregate']['hits']['20']}개로 바뀌었다. "
              f"RIP와 부모 테스트 기록을 함께 준 조건은 평균 {pct(parent['aggregate']['macro_aur20'])}였고 "
              f"직전 커밋의 유사 변이 기록도 주면 {pct(history['aggregate']['macro_aur20'])}였다. "
              f"같은 커밋에서 과거 라벨로 학습한 정적 앙상블은 {pct(sol['ensemble']['aggregate']['macro_aur20'])}였다.", ""]
    for stage in STAGES[1:]:
        s = result["stages"][stage]
        method = "gate/"+choice
        decision = s["selection"][method]
        selected = s["arms"][method]["aggregate"]
        full = s["arms"]["full/code"]["aggregate"]
        parent = s["arms"]["parent_kills"]["aggregate"]
        counts = s["arms"][method]["paired_vs_direct"]
        lines += [f"- **{STAGE_LABELS[stage].split(' · ')[1]}** · {name(method)}의 입력은 전체 코드 대비 "
                  f"{pct(decision['saved'])} 감소했고, 평균 Recall@1–20은 {pct(selected['macro_aur20'])}였다"
                  f"(전체 코드 {pct(full['macro_aur20'])}, 부모 kill 순위 {pct(parent['macro_aur20'])}). "
                  f"전체 코드와 커밋별 승/무/패는 {wtl(counts)}, 양성 없는 커밋은 {counts['no_positive']}개다. "
                  f"사전 기준을 {'충족했다' if decision['passes'] else '충족하지 못했다'}.", ""]
    lines += ["판정 조건은 모델별 전체 코드보다 입력 토큰을 25% 이상 절약하고, "
              "전체 코드와 부모 kill 순위 양쪽보다 평균 Recall@1–20이 높아지는 것이다. "
              "Sol의 전체 후보 조건은 Qwen 최종 점수를 본 뒤, Sol 점수를 보기 전에 두 모델에 같은 비교를 적용하도록 확장했다. "
              "커밋별 평균에는 확인 양성이 있는 커밋이 같은 비중으로 들어간다. "
              "R@K는 전체 양성을 분모로 합산한다. 미판정 후보는 순위에 유지한다.", "",
              "![모델별 입력 토큰과 순위 성능](cost-recall.png)", "",
              "두 축은 순위 결정에 사용한 입력 토큰과 평균 Recall@1–20이다. "
              "세로선은 25% 절약 지점이다. 가로선은 LLM을 호출하지 않는 부모 kill 수, 변경 줄 거리, 정적 앙상블의 성능이다.", ""]
    for stage in STAGES:
        s = result["stages"][stage]
        cohort = s["cohort"]
        stats = s["arms"]["distance"]["aggregate"]
        lines += [f"## {STAGE_LABELS[stage]}", "", f"{len(cohort)}커밋, 후보 {sum(c['candidates'] for c in cohort.values()):,}개, "
                  f"확인 양성 {stats['positives']}개, 양성 보유 {stats['positive_commits']}커밋.", ""]
        rows = []
        for arm in (*BASELINES,*stage_arms(stage,choice)):
            item = s["arms"][arm]
            m, c = item["aggregate"], item["cost"]
            def metric(k):
                n = m["hits"][str(k)]
                hits = f"{n:.2f}" if arm=="random" else str(n)
                return f"{hits}/{m['positives']}"
            rows.append([name(arm),pct(m["macro_aur20"]),*(metric(k) for k in (5,10,20)),c["requests"],
                         f"{c['input_tokens']:,}",f"{c['output_tokens']:,}",f"{c['seconds']:.1f}",
                         wtl(item["paired_vs_direct"])])
        lines += [table(["조건","평균 R@1–20","R@5 적중","R@10 적중","R@20 적중","요청","입력 토큰","출력 토큰",
                         "시간 합(초)","전체 코드 대비 승/무/패"],rows), ""]
        if "full/rip_code" in s["arms"]:
            base=s["arms"]["full/code"]["aggregate"]["macro_aur20"]
            rip=s["arms"]["full/rip_code"]["aggregate"]["macro_aur20"]
            lines += [f"같은 코드에 RIP 질문만 추가했을 때 평균 Recall@1–20은 {pct(base)}에서 {pct(rip)}가 됐다.", ""]
        if stage=="development":
            base=s["arms"]["full/parent"]["aggregate"]["macro_aur20"]
            rip=s["arms"]["full/rip_parent"]["aggregate"]["macro_aur20"]
            lines += [f"같은 부모 관측에서 RIP 질문을 추가한 비교는 {pct(base)} → {pct(rip)}였다.", ""]
            lines += [f"사전 규칙에 따라 **{LABELS[choice]}**를 채택했다. 선택 대상은 과거 요약과 유사 후보 "
                      "이력 두 가지였고, 동점에서는 입력 토큰이 작은 조건을 우선했다.", ""]
        else:
            pool_hits = sum(c["pool_positives"] for c in cohort.values())
            ceiling = s["pool_oracle"]["macro_aur20"]
            upper = s["pool_oracle"]["hits"]
            lines += [f"부모 kill 수로 고른 후보군에는 후보 {sum(c['pool'] for c in cohort.values()):,}개 및 확인 양성 "
                      f"{pool_hits}/{stats['positives']}개가 포함됐다. 후보군 안의 양성을 모두 앞에 놓고 "
                      f"나머지 순서를 고정했을 때 평균 Recall@1–20의 상한은 {pct(ceiling)}였다. "
                      f"R@5/10/20 적중 상한은 각 {upper['5']}/{upper['10']}/{upper['20']}개였다.", ""]
            lines += [table(["후보군 조건","전체 코드 대비 입력 절약","전체 코드보다 높음","부모 kill보다 높음",
                             "사전 기준"],[[name(m),pct(d["saved"]), "예" if d["beats_direct"] else "아니오",
                                "예" if d["beats_parent"] else "아니오","충족" if d["passes"] else "미충족"]
                              for m,d in s["selection"].items()]), ""]
        chosen_scope = "full/" if stage=="development" else "gate/"
        lines += [f"같은 {('전체 후보' if stage=='development' else '후보군')}에서 "
                  f"RIP + 부모 관측에 선택된 과거 이력을 더했을 때의 승/무/패는 "
                  f"{wtl(s['paired_history_vs_matched_parent'])}이다. "+changes_lines(s["history_movement"]), ""]
        if stage!="development":
            comparison = s["within_scope_history"]["full"]
            lines += ["전체 후보에서 과거 이력을 더한 비교에서는 승/무/패가 "
                      f"{wtl(comparison['paired'])}였다. "+changes_lines(comparison["examples"]), ""]
        projects = list(s["arms"]["distance"]["per_project"])
        rows = []
        for p in projects:
            sub = [c for c in cohort.values() if c["project"]==p]
            hits = sum(c["sites_with_prior_witness"] for c in sub)
            count = sum(c["candidates"] for c in sub)
            positives = sum(c["positives"] for c in sub)
            positive_support = sum(c["positive_sites_with_prior_witness"] for c in sub)
            rows.append([p,len(sub),positives,f"{hits}/{count}",f"{positive_support}/{positives}",
                         *[pct(s["arms"][m]["per_project"][p]["macro_aur20"])
                           for m in ("parent_kills","full/code",chosen_scope+"rip_parent",chosen_scope+choice)]])
        lines += [table(["프로젝트","커밋","확인 양성","과거 witness가 있는 후보/전체",
                         "과거 witness가 있는 확인 양성/확인 양성",
                         "부모 kill","전체 코드","같은 범위 RIP + 부모","같은 범위 + 과거 이력"],rows), ""]
        if stage=="final-qwen":
            pc = sum(c["positives"] for c in cohort.values())
            pw = sum(c["positive_sites_with_prior_witness"] for c in cohort.values())
            match = Counter()
            for c in cohort.values():
                match.update(c["positive_history_matches"])
            counts = " · ".join(f"{label} {match[key]}개" for key,label in
                        (("function+operator","같은 파일·함수·연산자 계열"),("file+operator","같은 파일·연산자 계열"),
                         ("operator","연산자 계열만 일치"),("none","일치 없음")) if match[key])
            lines += [f"두 모델의 최종 확인 양성 {pc}개 중 선택된 유사 후보 그룹에서 과거 witness가 "
                      f"하나라도 관측된 것은 {pw}개였다. 확인 양성의 조회 범위는 {counts}였다. "
                      "실행된 과거 테스트에서 증거를 관측한 범위를 나타낸다.", ""]
        lines += ["<details><summary>전체 커밋 결과</summary>", "",
                  table(["프로젝트","사례","후보","확인 양성","후보군 내 양성/크기","부모 kill",
                         "전체 코드","같은 범위 RIP + 부모","같은 범위 + 과거 이력"], [
                      [c["project"],c["case"],c["candidates"],c["positives"],f"{c['pool_positives']}/{c['pool']}",
                       *[pct(s["arms"][m]["per_commit"][uid]["aur"]) for m in
                         ("parent_kills","full/code",chosen_scope+"rip_parent",chosen_scope+choice)]]
                      for uid,c in sorted(cohort.items(),key=lambda pair:(pair[1]["project"],pair[1]["date"],pair[0]))]),
                  "", "</details>", ""]
    lines += ["## 추가 추론 없이 부모 kill 수로 동점 해소", "",
              "최종 응답을 채점하기 전 정한 보조 분석이다. 전체 코드 조건의 원래 0–4 등급을 유지하고, "
              "동점만 부모 kill 수 내림차순, 변경 줄 거리, 후보 ID 순으로 정렬했다. "
              "후보군 방식의 사전 통과 판정에는 포함하지 않았다.", ""]
    secondary_rows = []
    for stage in STAGES[1:]:
        s=result["stages"][stage]
        d=s["secondary_parent_tiebreak"]
        ties=sum(v["tied_pairs"] for v in d["ties"].values())
        all_pairs=sum(v["within_commit_pairs"] for v in d["ties"].values())
        vals = [s["arms"][k]["aggregate"]["macro_aur20"] for k in ("full/code","parent_kills")]
        secondary_rows.append([STAGE_LABELS[stage].split(" · ")[1],pct(vals[0]),pct(vals[1]),pct(d["aggregate"]["macro_aur20"]),
                               f"{d['aggregate']['hits']['20']}/{d['aggregate']['positives']}",pct(ties/all_pairs),
                               wtl(d["paired_vs_full"]), f"{d['cost']['input_tokens']:,}", d["additional_calls"]])
    lines += [table(["모델","기존 코드","부모 kill","동점 해소 평균 R@1–20","R@20 적중","등급 동점 후보 쌍",
                     "코드 대비 승/무/패","전체 입력 토큰","추가 요청"], secondary_rows), ""]
    lines += ["## 실행 시간과 비용", "",
              "Qwen의 조건별 시간은 두 GPU에서 여러 조건을 함께 처리한 배치 시간을 요청에 균등 배분한 합이다. "
              "Sol은 독립 세션 경과 시간을 합산했으며, 동시 실행한 세션의 시간은 겹칠 수 있다.", ""]
    devices = sorted({w["device"] for stage in ("development","final-qwen")
                      for w in result["stages"][stage]["timing"]["cold_worker_seconds"]})
    lines += ["Qwen3-8B는 H200 GPU " + ", ".join(map(str,devices)) + "에서 실행했다.", ""]
    rows = []
    for stage in STAGES:
        s = result["stages"][stage]
        t = s["timing"]
        ca = [s["arms"][a]["cost"] for a in stage_arms(stage,choice)]
        rows.append([STAGE_LABELS[stage], datetime.fromtimestamp(t["start_unix"],timezone.utc).isoformat(timespec="seconds"),
                     datetime.fromtimestamp(t["end_unix"],timezone.utc).isoformat(timespec="seconds"),
                     f"{t['wall_with_cold_seconds']:.1f}", f"{t['cold_sum_seconds']:.1f}" if t["cold_worker_seconds"] else "—",
                     f"{t['summed_batch_or_session_seconds']:.1f}",sum(c["requests"] for c in ca),
                     sum(c["calls"] for c in ca),f"{sum(c['cached_input_tokens'] for c in ca):,}"])
    lines += [table(["단계","시작(UTC)","마지막 응답(UTC)","경과 초","GPU 준비 초 합","배치·세션 초 합",
                     "요청","시도","캐시 입력 토큰"],rows), "",
              f"첫 워커·요청 시작부터 마지막 응답까지 단계 간 간격을 포함해 "
              f"{result['campaign_wall_seconds']:.1f}초가 지났다. Qwen의 GPU 준비 시간에는 모델 로딩과 초기화가 포함된다. "
              "Sol 내부 하드웨어 준비 시간은 제공되지 않는다. 입력 토큰은 캐시를 포함한 사용량이다.", "",
              "비용은 이번 순위 추론 범위다. 부모의 전체 변이 실행 결과와 기존 정책의 실행·요약을 캐시에서 읽었다. "
              "이를 새로 취득하는 비용, 학습된 앙상블의 학습비, 후속 네이티브 테스트와 결함 검출 시간은 측정 범위 밖이다. "
              "이력의 witness는 그때 실제 관측된 테스트의 증거이며, witness가 없는 사례에는 미실행·미판정이 포함된다.", "",
              "고정 후보군은 변이 수의 30%를 올림하고 최소 10개까지 선택한다(전체 수로 제한). "
              "같은 등급은 변경 줄 거리와 후보 ID로 정렬했다. 무작위 기준선은 추출 없이 계산한 기대 적중 수다. "
              "앙상블 기준선은 MuDelta의 소스 수준 정적 특성 일부(변이 연산자, AST 문맥, diff와의 위치 관계)를 사용한다. "
              "같은 프로젝트의 이전 커밋을 복원추출해 XGBoost 모델 16개를 학습하고 후보별 평균 순위로 정렬한 "
              "기존 측정값을 해당 커밋에 맞춰 재사용했다. [기존 앙상블 실험](../ensemble-verification/README.md)", "",
              "[사전 프로토콜](protocol.md) · [개발 선택](development-choice.json) · [모든 조건·커밋 결과](results.json) · "
              "[검증용 압축 응답](graded-receipts.json.gz) · [벡터 그림](cost-recall.pdf)", "",
              "## 결과 검증과 재실행", "",
              "저장소 루트에서 Python 3.12 이상으로 실행한다. 첫 명령은 별도 채점 구현으로 원본 벤치마크의 "
              "후보·부모 관측·정답, 커밋별 순위 지표와 채택 기준을 확인한다. 두 번째는 보관된 응답과 모델 입력 "
              "서명·시간·비용을 대조한다. 두 검증 모두 Python 표준 라이브러리와 저장소에 포함된 파일만 사용한다.", "",
              "```sh", "scripts=src/ours/qwen_sweep", 'python3 "$scripts/replay_history_prompt_report.py"',
              'python3 "$scripts/history_prompt_report.py" --verify-only', "```", "",
              "그림만 재생성하려면 Matplotlib 환경에서 두 번째 명령에 "
              "`--figure-output /tmp/history-cost-recall.pdf`를 추가한다.", "",
              "동일한 [입력 스냅샷](case-inputs.json.gz)으로 새 추론을 실행하려면 Linux에서 아래 명령을 사용한다. "
              "Qwen3-8B 체크포인트 `b968826d9c46dd6066d109eabc6255188de91218`을 Hugging Face 캐시에 준비하고, "
              "CUDA용 vLLM·PyTorch, jsonschema, Matplotlib이 설치된 Python 환경을 활성화한다. "
              "실험 환경은 vLLM 0.26.0+cu129와 PyTorch 2.11.0+cu129였다. 워커는 GPU 0·1을 조회한다. "
              "Sol에는 GPT-6.2 Sol (Low)을 사용할 수 있는 로그인된 Codex CLI가 필요하다.", "",
              "아래 Bash 명령은 입력과 채점 자료를 새 디렉터리에 복사한다. 새 응답으로 개발 표현을 선택한 뒤 "
              "두 모델의 최종 비교와 보고서를 생성한다. 같은 디렉터리에서 실행기를 다시 호출하면 저장된 응답부터 이어진다.", "",
              "```bash", 'export HISTORY_PYTHON="$(command -v python3)"', 'rerun_dir="$(mktemp -d)"',
              'evaluation=docs/final-evaluation',
              'tar -cf - src/ours/qwen_sweep/*.py src/ours/llm_augmentation/*.py src/history_selection/*.py \\',
              '  datasets/cohort-50 "$evaluation"/{ensemble-verification,history-static-ablation}/results.json \\',
              '  "$evaluation"/history-prompts/{case-inputs.json.gz,protocol.md} | tar -xf - -C "$rerun_dir"',
              'cd "$rerun_dir"', "scripts=src/ours/qwen_sweep",
              '"$HISTORY_PYTHON" "$scripts/run_history_prompts.py" --sol-workers 6',
              '"$HISTORY_PYTHON" "$scripts/history_prompt_report.py"', "```", ""]
    failed=result["stages"]["final-sol"]["discarded_attempt_cost"]
    if failed["attempts"]:
        idx=lines.index("## 실행 시간과 비용")+2
        lines[idx:idx]=[f"Sol에서는 채점에 쓰지 못한 시도 {failed['attempts']}회도 발생했다. "
                        f"확인된 추가 사용량은 입력 {failed['input_tokens']:,}토큰, 출력 {failed['output_tokens']:,}토큰이다"
                        f"(출력 중 추론 {failed['reasoning_output_tokens']:,}토큰). "
                        f"성공 요청 내부의 재시도 {failed['within_successful_retries']}회와 그 밖에 종료된 시도 "
                        f"{failed['outside_successful_retries']}회를 한 번씩 집계했다. "
                        f"사용량 미확인은 {failed['attempts_unknown_usage']}회다. 이 비용은 조건별 유효 응답 토큰과 별도로 계산했다. "
                        "Sol의 표기된 실행 구간은 채점에 쓰인 세션의 첫 시작부터 마지막 종료까지다.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Recompute results from the reduced archive")
    parser.add_argument("--figure-output", type=Path, help="Render the verified figure to a separate PDF or PNG")
    args = parser.parse_args()
    if args.figure_output and (not args.verify_only or args.figure_output.suffix.lower() not in (".png",".pdf")):
        parser.error("--figure-output requires --verify-only and a .pdf or .png path")
    choice_file = study.REPORT / "development-choice.json"
    if not choice_file.is_file():
        parser.error("Seal the development choice with history_prompt_study.py choose before evaluating final")
    choice_record = study.read(choice_file)
    choice = choice_record["selected"]
    if choice not in ("prose","retrieved"):
        raise ValueError("Unrecognized development choice")
    cases = study.inputs()
    truth = study.truth_ids()
    ensemble = ensemble_baseline(cases,truth)
    dest = study.REPORT / "graded-receipts.json.gz"
    source_hash = hashlib.sha256((study.REPORT / "case-inputs.json.gz").read_bytes()).hexdigest()
    if args.verify_only:
        archive = json.loads(gzip.decompress(dest.read_bytes()))
        if (archive["choice_sha256"],archive["input_sha256"]) != (sha(choice_record),source_hash):
            raise ValueError("Choice or frozen cohort fingerprint differs")
    else:
        archive = dict(choice_sha256=sha(choice_record),input_sha256=source_hash,stages={})
    result = dict(choice=choice, stages={})
    for stage in STAGES:
        subset = {uid:c for uid,c in cases.items() if c["split"]==("development" if stage=="development" else "final")}
        if not args.verify_only:
            ranks, _, rows = study.scored(stage,cases,truth)
            archive["stages"][stage] = archive_live(stage,rows,study.read(study.WORK/(stage+"-map.json")))
        data = analyze(stage,subset,truth,choice,archive["stages"][stage],ensemble)
        if not args.verify_only:
            for arm, by_case in ranks.items():
                if any(sorted(positive)!=data["arms"][arm]["per_commit"][uid]["positive_ranks"]
                       for uid,positive in by_case.items()):
                    raise ValueError("Independent ranking calculation disagrees")
        if stage=="development":
            scores = {n:dict(macro=data["arms"]["full/"+n]["aggregate"]["macro_aur20"],
                             input_tokens=data["arms"]["full/"+n]["cost"]["input_tokens"]) for n in ("prose","retrieved")}
            if any(not math.isclose(v["macro"],choice_record["comparison"][m]["macro"],abs_tol=1e-12)
                   or v["input_tokens"] != choice_record["comparison"][m]["input_tokens"] for m,v in scores.items()):
                raise ValueError("Development receipts disagree with the frozen choice")
            winner = min(scores,key=lambda n:(-choice_record["comparison"][n]["macro"],scores[n]["input_tokens"],n))
            if winner!=choice:
                raise ValueError("Predeclared development decision rule disagrees")
        result["stages"][stage] = data
    times = [s["timing"] for s in result["stages"].values()]
    result["campaign_wall_seconds"] = max(t["end_unix"] for t in times)-min(t["start_unix"] for t in times)
    target = study.REPORT / "results.json"
    if args.verify_only:
        if result!=study.read(target):
            raise ValueError("Replayed results differ from publication")
        if args.figure_output:
            plot(result,args.figure_output)
        print("Verified frozen request signatures, grades, rankings, costs and the development selection.")
    else:
        study.store(dest,archive)
        study.store(target,result)
        plot(result)
        (study.REPORT/"README.md").write_text(markdown(result))
        print(f"Wrote results, reduced receipts, figure and README to {study.REPORT}")


if __name__=="__main__":
    main()
