"""Audit a completed cohort and export the tables and compressed raw observations."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
from statistics import mean, median
import subprocess
import tarfile
from tempfile import TemporaryDirectory
from time import monotonic

from acquire import WORK, case_dir, read_stage
from campaign import states
from cohort import DATA, HERE, PROJECTS, ROOT, cohort, load, save
from evaluation import evaluate, labels, summarize
from consensus import verified_reference
from feature_baseline import select
from selection import MODEL, REVISION, budget

DEFAULT = HERE/"results/full-cohort"


def table(file, rows):
    with file.open("w",newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ratio(a,b):
    return a/b if b else None


def score_filters(pre, post, run):
    counts = dict(scheduled=0,possible=0,returned=0,skipped=0,known_skipped=0,bad_reuse=0,
                  reference_pairs=0, known_predictions=0, correct_predictions=0,
                  rerun_comparable=0,rerun_disagreements=0, witness_pairs=0, observed_witness_pairs=0,
                  relevant_selected=0, relevant_observed=0, unknown_reference=0)
    valid = {t for t,v in pre["original"].items() if v is not None}
    for key,record in run["mutants"].items():
        chosen = set(run["tests"][key])
        if chosen-valid or record["outcomes"].keys()-chosen:
            raise ValueError("Rerun outside the registered test set")
        counts["possible"]+=len(valid)
        counts["scheduled"]+=len(chosen)
        counts["skipped"]+=len(valid-chosen)
        counts["returned"]+=sum(v is not None for v in record["outcomes"].values())
        witnesses, found = 0,0
        for test in valid:
            old = pre["mutants"][key]["outcomes"].get(test)
            new = post["mutants"][key]["outcomes"].get(test)
            current = post["original"].get(test)
            if None in (old,new,current):
                counts["unknown_reference"]+=1
                continue
            counts["reference_pairs"]+=1
            expected = new!=current
            old_kill = old!=pre["original"][test]
            witness = expected and new!=old
            witnesses += int(witness)
            if test in chosen:
                observed = record["outcomes"].get(test)
                if observed is None or run["original"].get(test)!=current:
                    continue
                counts["rerun_comparable"]+=1
                counts["rerun_disagreements"]+=int(observed!=new)
                predicted = observed!=current
                found+=int(witness and observed==new)
            else:
                counts["known_skipped"]+=1
                counts["bad_reuse"]+=int(old_kill!=expected)
                predicted = old_kill
            counts["known_predictions"]+=1
            counts["correct_predictions"]+=int(predicted==expected)
        counts["witness_pairs"]+=witnesses
        counts["observed_witness_pairs"]+=found
        counts["relevant_selected"]+=int(witnesses>0)
        counts["relevant_observed"]+=int(found>0)
    return counts


def selection_summary(rows):
    out = []
    for project in PROJECTS:
        cases = [r for r in rows if r["project"]==project]
        for arm in sorted(cases[0]["arms"]):
            sr = [r["arms"][arm] for r in cases]
            hits = sum(a["hits"] for a in sr)
            k = sum(a["budget"] for a in sr)
            unknown_k = sum(a["unknown_selected"] for a in sr)
            pos = sum(r["positives"] for r in cases)
            unknown = sum(r["unknown"] for r in cases)
            out.append(dict(project=project, method=arm, commits=len(cases),selected=k,
                            hits=hits, unknown_selected=unknown_k, positives=pos,
                            distinct_file_lines_per_commit_sum=sum(a["positive_sites"] for a in sr),
                            confirmed_precision=ratio(hits,k),precision_upper=ratio(hits+unknown_k,k),
                            recall_of_confirmed=ratio(hits,pos),recall_lower=ratio(hits,pos+unknown-unknown_k),
                            recall_upper=ratio(hits+unknown_k,pos+unknown_k),
                            macro_confirmed_precision=mean(a["precision_lower"] for a in sr)))
    return out


def formatted(value):
    return "–" if value is None else f"{100*value:.1f}%"


def finish(destination):
    run_path = WORK/"run"
    campaign = load(run_path/"campaign.json")
    if campaign["expected"]!=102 or campaign["completed"]!=102 or campaign["failed"]:
        raise ValueError(f"Incomplete GPU campaign: {campaign}")
    replication = load(run_path/"repeat.json")
    if replication["tasks"]!=68 or replication["failures"]:
        raise ValueError(f"Incomplete independent replication: {replication}")
    results, filter_rows, timing, case_info, history = [],[],[],[],{}
    exports = []
    agent_starts = []
    replay_attempt = run_path/"repeat-thread-attempt.json"
    interrupted = load(replay_attempt) if replay_attempt.exists() else {}
    migration = {(str(row["case"]),row["side"]):row for row in
                 (load(run_path/"first-batch-costs.json") if (run_path/"first-batch-costs.json").exists() else [])}
    for project in PROJECTS:
        plans = [load(case_dir(c)/"plan.json") for c in cohort(project)]
        if len(plans)!=(18 if project==PROJECTS[0] else 16):
            raise ValueError("Missing registered commits")
        earlier = []
        for plan in sorted(plans,key=lambda r:(int(r["date"]),r["post"])):
            folder = case_dir(plan)
            pre,post,base,model = [read_stage(folder,plan,s) for s in ("pre","post","static","model")]
            online,controls,dec,plain_dec = [load(folder/f) for f in
                    ("online.json","controls.json","decisions.json","plain-decisions.json")]
            agent_starts.extend(r["started"] for r in (model,online,controls))
            state = states(plan,campaign["batch"])
            if any(r["state"]!=state for r in (model,online,controls)):
                raise ValueError(f"Mixed protocol at {folder}")
            seen = [h for h in earlier if int(h[0]["date"])<int(plan["date"])]
            if online["previous"]!=[history[p["post"]] for p,_ in seen]:
                raise ValueError("Feedback crossed a time or project boundary")
            history[plan["post"]] = online["memory"]
            baseline = select(plan,seen)
            raw_pre,raw_post = pre,post
            pre,post,first_pre,repeat,recovered,recovered_again,agreement = verified_reference(folder,plan,raw_pre,raw_post)
            first_truth = labels(first_pre,raw_post)
            for run in (folder,folder/"repeat"):
                recovery_path = run/"parent-label-recovery.json"
                if recovery_path.exists():
                    exports.append(recovery_path)
            exports.extend(folder/"repeat"/(s+".json") for s in ("pre","post"))
            truth = labels(pre,post)
            earlier.append((plan,truth))
            candidates = {r["id"] for r in plan["candidates"]}
            if len(candidates)!=plan["eligible"] or truth.keys()!=candidates:
                raise ValueError("Incomplete paired population")
            if dec["selected"]!=online["selected"] or plain_dec["selected"]!=controls["plain"]["selected"]:
                raise ValueError("Execution differs from the frozen decision")
            repeated_selector = plain_dec["rolling"]
            if (model["prompts"]["no_history"] != repeated_selector["prompts"]["no_history"] or
                    model["selections"]["no_history"] != repeated_selector["selections"]["no_history"]):
                raise ValueError(f"Independent no-history rankings used different prompts or selections for {plan['case']}")
            selections = {**base["selections"],**model["selections"],"full_pipeline":online["selected"],
                          "plain_pipeline":controls["plain"]["selected"],"static_xgboost":baseline["selected"]}
            result = evaluate(plan,pre,post,selections)
            results.append(result)
            case = {"project":project,"case":plan["case"],"post":plan["post"]}
            rows = {**controls["runs"],**online["runs"],"plain_pipeline":controls["plain"]["runs"]["filter_no_history"]}
            for name,run in rows.items():
                expected = set(controls["plain"]["selected"] if name=="plain_pipeline" else online["selected"])
                if run["mutants"].keys()!=expected:
                    raise ValueError("Filtering control used different candidate IDs")
                filter_rows.append({**case,"method":name,**score_filters(pre,post,run),
                                    "setup_seconds":run["setup_seconds"],"native_seconds":run["wall_seconds"],
                                    "mutant_build_seconds":sum(v["build_seconds"] for v in run["mutants"].values()),
                                    "mutant_test_seconds":sum(v["test_seconds"] for v in run["mutants"].values())})
            clocks = {**case,"source_context_seconds":load(folder/"prepare-time.json")["seconds"]}
            clocks["oracle_recovery_seconds"] = recovered["setup_seconds"] + sum(r["seconds"] for r in recovered["mutants"].values())
            clocks["repeat_recovery_seconds"] = recovered_again["setup_seconds"] + sum(r["seconds"] for r in recovered_again["mutants"].values())
            for phase,raw in (("pre",raw_pre),("post",raw_post)):
                prior_attempt = str((folder/"repeat"/(phase+".partial.json")).relative_to(WORK))
                clocks[phase+"_repeat_setup_seconds"] = repeat[phase]["setup_seconds"] + (
                    interrupted.get("partial",{}).get(prior_attempt,{}).get("initial_setup_seconds",0))
                clocks[phase+"_repeat_mutant_seconds"] = sum(r["seconds"] for r in repeat[phase]["mutants"].values())
                clocks[phase+"_repeat_build_seconds"] = sum(r.get("build_seconds",0) for r in repeat[phase]["mutants"].values())
                clocks[phase+"_repeat_test_seconds"] = sum(r.get("test_seconds",0) for r in repeat[phase]["mutants"].values())
                extra = migration.get((str(plan["case"]),phase),{}) if project==PROJECTS[0] else {}
                clocks[phase+"_setup_original_seconds"] = raw["setup_seconds"] + (
                    extra.get("setup_seconds",0) if not extra.get("complete") else 0)
                clocks[phase+"_mutant_seconds"] = sum(r["seconds"] for r in raw["mutants"].values())
                clocks[phase+"_build_seconds"] = sum(r.get("build_seconds",0) for r in raw["mutants"].values())
                clocks[phase+"_test_seconds"] = sum(r.get("test_seconds",0) for r in raw["mutants"].values())
            for mode in model["cost"]:
                clocks[mode+"_rank_seconds"] = model["cost"][mode]["seconds"]
                clocks[mode+"_rank_tokens"] = model["cost"][mode]["input_tokens"]
            for prefix,receipt,decisions,sel,arm in [
                    ("full",online,dec,"rolling_groups","full_pipeline"),
                    ("plain",controls["plain"],plain_dec,"no_history","filter_no_history")]:
                clocks[prefix+"_e2e_seconds"] = receipt["wall_seconds"]
                clocks[prefix+"_context_seconds"] = receipt["context_seconds"]
                clocks[prefix+"_rank_seconds"] = decisions["rolling"]["cost"][sel]["seconds"]
                clocks[prefix+"_rank_tokens"] = decisions["rolling"]["cost"][sel]["input_tokens"]
                clocks[prefix+"_filter_seconds"] = decisions["filtering"][arm]["cost"]["seconds"]
                clocks[prefix+"_filter_tokens"] = decisions["filtering"][arm]["cost"]["input_tokens"]
                clocks[prefix+"_native_seconds"] = receipt["runs"][arm]["wall_seconds"]
            for k in ("seconds","input_tokens","output_tokens"):
                clocks["feedback_"+k] = online["feedback"][k]
            clocks["xgboost_seconds"] = baseline["seconds"]
            timing.append(clocks)
            use = raw_pre["original"]
            case_info.append({**case,"case_ids":",".join(map(str,plan["ids"])),"pre":plan["pre"],
                              "paired_mutants":len(candidates),"selected_budget":budget(len(candidates)),
                              "parent_tests_discovered":len(use),"parent_tests_eligible":result["tests"],
                              "unknown_current_original_tests":",".join(t for t,v in pre["original"].items()
                                                                        if v is not None and post["original"][t] is None),
                              "first_pass_positive":sum(r["relevant"] is True for r in first_truth.values()),
                              "positives":result["positives"],"unknown":result["unknown"],
                              "pre_disagreements":agreement["pre"]["different_known_pairs"],
                              "post_disagreements":agreement["post"]["different_known_pairs"],
                              "pre_repeat_comparable":agreement["pre"]["both_known_pairs"],
                              "post_repeat_comparable":agreement["post"]["both_known_pairs"],
                              "negative_on_suite":len(candidates)-result["positives"]-result["unknown"],
                              "parent_coverage_build_errors":sum("error" in r for r in raw_pre["mutants"].values()),
                              "parent_build_errors_after_recovery":sum("error" in r for r in first_pre["mutants"].values()),
                              "current_build_errors":sum("error" in r for r in raw_post["mutants"].values()),
                              "excluded_parent_classes":",".join(raw_pre["excluded_classes"]),"xgboost_trained":baseline["trained"]})
            save(folder/"xgboost.json",baseline)
            save(folder/"evaluation.json",result)
            names = ("plan.json","pre.json","post.json","static.json","model.json","online.json","controls.json",
                     "decisions.json","control-decisions.json","plain-decisions.json","prepare-time.json","xgboost.json","evaluation.json")
            exports.extend(folder/name for name in names)
    table(destination/"commits.csv",case_info)
    table(destination/"timing.csv",timing)
    table(destination/"test_filtering.csv",filter_rows)
    selection = selection_summary(results)
    table(destination/"mutant_selection.csv",selection)
    grouped = {p:summarize([r for r in results if r["project"]==p]) for p in PROJECTS}
    save(destination/"paired-comparisons.json",grouped)
    logs = [p for p in sorted(run_path.rglob("*")) if p.is_file() and not p.name.endswith(".lock")]
    with tarfile.open(destination/"observations.tar.gz","w:gz",compresslevel=5) as tar:
        for file in exports+logs:
            tar.add(file,arcname=str(file.relative_to(WORK)),recursive=False)
    provenance = {"gpu_campaign":campaign,"oracle_repeat":replication,"model":MODEL,"model_revision":REVISION,
                  "base_repository":subprocess.check_output(["git","-C",ROOT,"rev-parse","HEAD"],text=True).strip(),
                  "benchmark_archives":{p:load(DATA/p/"manifest.json")["source_archive"] for p in PROJECTS},
                  "platform":platform.platform(),"gpu_workers":[load(p) for p in sorted(run_path.glob("gpu-*.json"))],
                  "source_sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(HERE.iterdir())
                                   if p.suffix in (".py",".java",".json") or p.name.startswith("requirements")},
                  "native_start_utc":(run_path/"acquisition-started").read_text().strip(),
                  "native_end_utc":max(p.read_text().strip() for p in (run_path/"acquisition-ended",run_path/"native-retry-ended") if p.exists()),
                  "runtime_versions":{"python":platform.python_version(),"driver":subprocess.check_output(
                      ["nvidia-smi","--query-gpu=driver_version","--format=csv,noheader"],text=True).splitlines()[0],
                      "xgboost":__import__("xgboost").__version__},
                  "random_seeds":list(range(100)),
                  "coverage_marker_unavailable":sum(r["parent_coverage_build_errors"] for r in case_info),
                  "evidence_sha256":hashlib.sha256((destination/"observations.tar.gz").read_bytes()).hexdigest()}
    replay_log = run_path/"repeat-recover.log"
    recovered_files = [file for file in exports if file.parent.name=="repeat" and file.name=="parent-label-recovery.json"]
    if replay_log.exists():
        recovered_files.append(replay_log)
    repeat_end = max([datetime.fromisoformat(replication["ended"])] + [
        datetime.fromtimestamp(file.stat().st_mtime,timezone.utc) for file in recovered_files])
    end = max(datetime.fromisoformat(campaign["ended"]),repeat_end)
    first = datetime.fromisoformat(provenance["native_start_utc"])
    cost_file = run_path/"first-batch-provenance.json"
    overall_start = min([first]+([datetime.fromisoformat(r["started"]) for r in load(cost_file)] if cost_file.exists() else []))
    provenance["observed_elapsed"] = {
        "first_retained_acquisition_utc":overall_start.isoformat(), "full_scope_acquisition_utc":first.isoformat(),
        "last_measurement_utc":end.isoformat(),"from_first_retained_acquisition_seconds":(end-overall_start).total_seconds(),
        "from_full_scope_acquisition_seconds":(end-first).total_seconds(),
        "final_campaign_wall_seconds":(datetime.fromisoformat(campaign["ended"])-datetime.fromisoformat(campaign["started"])).total_seconds(),
        "agent_task_span_seconds":(datetime.fromisoformat(campaign["ended"])-min(datetime.fromisoformat(t) for t in agent_starts)).total_seconds(),
        "repeat_oracle_wall_seconds":(repeat_end-datetime.fromisoformat(interrupted["started"])).total_seconds()
            if interrupted else provenance["oracle_repeat"]["wall_seconds"]}
    save(destination/"provenance.json",provenance)
    write_summary(destination,case_info,selection,filter_rows,timing,grouped,provenance)


def write_summary(folder, cases, selection, filter_rows, timing, paired, provenance):
    by_arm = {(r["project"],r["method"]):r for r in selection}
    lines = ["# 전체 코호트 실험", "", "## 결과 요약",""]
    for project in PROJECTS:
        plain,raw,full = [by_arm[project,m] for m in ("plain_pipeline","raw_history","full_pipeline")]
        filters = [r for r in filter_rows if r["project"]==project and r["method"]=="full_pipeline"]
        found = sum(r["relevant_observed"] for r in filters)
        lines.append(f"- **{project}** — 같은 {full['selected']:.0f}개를 고를 때 이력 없는 모델은 "
                     f"{plain['hits']:.0f}개, 부모 이력을 직접 제시한 모델은 {raw['hits']:.0f}개, "
                     f"그룹과 순차 피드백을 함께 쓴 모델은 {full['hits']:.0f}개 적중. "
                     f"전체 방법이 테스트를 제한한 뒤 실제 증거까지 재현한 mutant는 {found}개.")
    lines += ["","Coreutils는 회귀를 도입한 변경을, Commons CSV는 버그를 수정한 변경을 평가했다. "
              "C는 고정 CLI 입력, Java는 부모 버전에서 반복 통과한 JUnit 메서드를 사용했다.", "",
              "| 프로젝트 | 커밋 | 후보 | 선택 예산 합 | 두 번 확인된 관련 mutant | 판정 보류 |",
              "|---|---:|---:|---:|---:|---:|"]
    for p in PROJECTS:
        rows = [r for r in cases if r["project"]==p]
        lines.append("| "+ " | ".join(map(str,[p,len(rows),*[sum(r[k] for r in rows) for k in
                                                          ("paired_mutants","selected_budget","positives","unknown")]]))+" |")
    for p in PROJECTS:
        rows = [r for r in cases if r["project"]==p]
        positive = [r for r in rows if r["positives"]]
        if positive:
            top = max(positive,key=lambda r:r["positives"])
            lines += ["", f"{p}에서 양성을 확인한 커밋은 {len(positive)}/{len(rows)}개다. " +
                      (f"사례 {top['case']}에 확인된 양성 {sum(r['positives'] for r in rows)}개 중 {top['positives']}개가 있다."
                       if len(positive)>3 else "해당 사례는 "+", ".join(r["case"] for r in positive)+"다.")]
        for r in rows:
            if r["unknown_current_original_tests"] and r["unknown"]==r["paired_mutants"]:
                lines.append(f"{r['case']}에서는 변경 후 원본 테스트 결과를 확정할 수 없어 후보 {r['unknown']}개가 모두 보류됐다 "
                             f"(`{r['unknown_current_original_tests']}`).")
    lines += ["","## Mutant 선택","", "선택 수와 적중 수는 커밋 합계다. Precision은 확인된 적중 수를 전체 선택 수로 나눈 하한이다. "
              "Recall은 테스트에서 관련성이 확인된 mutant 중 선택한 비율이다. 무작위 값은 100개 고정 시드의 평균이다.","",
              "| 프로젝트 | 방법 | 적중 / 선택 | Precision 하한 | 확인된 양성 Recall |",
              "|---|---|---:|---:|---:|"]
    for r in selection:
        lines.append(f"| {r['project']} | {r['method']} | {r['hits']:.2f} / {r['selected']:.0f} | {formatted(r['confirmed_precision'])} | {formatted(r['recall_of_confirmed'])} |")
    lines += ["", "전체 방법과 이력 없는 모델의 커밋별 적중 수를 같은 예산에서 비교했다. "
              "신뢰구간은 커밋을 2,000번 복원 추출해 계산한 평균 precision 차이다.","",
              "| 프로젝트 | 전체 방법 승 / 무 / 패 | 평균 precision 차이 (95% 구간, %p) |",
              "|---|---:|---:|"]
    for p in PROJECTS:
        row = paired[p]["full_pipeline_minus_plain_pipeline"]
        lo,hi = row["bootstrap_95"]
        outcomes = " / ".join(map(str,row["win_tie_loss"]))
        lines.append(f"| {p} | {outcomes} | {100*row['delta_confirmed_precision']:+.1f} ({100*lo:+.1f}, {100*hi:+.1f}) |")
    audit_file = WORK/"run/input-order-audit/audit.json"
    if audit_file.exists():
        audit = load(audit_file)
        lines += ["", "### 입력 순서가 달랐던 첫 실행","",
                  f"처음에는 저장된 계획과 즉석에서 재구성한 계획의 JSON 키 순서가 달랐다. "
                  f"후보 {audit['identical_fields']:,}개 모두 필드의 값은 같았다. "
                  "이전 실행도 동일한 두 차례의 정답 측정으로 채점했으며, 위 주평가와 구분해 보관했다. "
                  "주평가에서는 모든 에이전트의 키 순서를 정렬하고, 같은 이력 없는 모델이 양쪽 경로에서 받은 "
                  "프롬프트와 상위 선택 목록이 정확히 일치하는지 확인했다.","",
                  "| 이전 입력 순서 | 이력 없는 독립 선택 | 이력 없는 E2E 선택 | 전체 방법 E2E 선택 |",
                  "|---|---:|---:|---:|"]
        old = {(r["project"],r["method"]):r["hits"] for r in audit["selection"]}
        for p in PROJECTS:
            lines.append(f"| {p} | {old[p,'no_history']:.0f} | {old[p,'plain_pipeline']:.0f} | {old[p,'full_pipeline']:.0f} |")
    lines += ["","## 테스트 선택과 실제 시간","",
              "아래 다섯 정책은 각 커밋에서 전체 파이프라인이 선택한 동일 mutant를 사용했다. 재사용 오류율은 생략한 쌍 중 이전·현재 kill 여부를 모두 확인할 수 있는 쌍에서 계산했다.",
              "","| 프로젝트 | 정책 | 재실행 / 전체 쌍 | 재사용 오류 / 판정 가능 | 발견한 관련 mutant / 선택된 양성 |",
              "|---|---|---:|---:|---:|"]
    for p in PROJECTS:
        for name in ("run_all","parent_reach_reuse","kill_reach_priority","filter_no_history","full_pipeline"):
            rows = [r for r in filter_rows if r["project"]==p and r["method"]==name]
            def total(k): return sum(r[k] for r in rows)
            lines.append(f"| {p} | {name} | {total('scheduled')} / {total('possible')} | {total('bad_reuse')} / {total('known_skipped')} | {total('relevant_observed')} / {total('relevant_selected')} |")
    lines += ["", "같은 mutant를 선택한 뒤 전체 테스트 실행과 LLM 필터를 비교했다. "
              "필터 시간에는 테스트를 고르는 추론과 현재 원본·mutant의 빌드 및 실제 재실행이 포함된다. 중앙값은 커밋 단위다.","",
              "| 프로젝트 | 전체 테스트 | 필터 판단 + 선택 테스트 | 생략한 실행 비율 |","|---|---:|---:|---:|"]
    for p in PROJECTS:
        all_runs = [r for r in filter_rows if r["project"]==p and r["method"]=="run_all"]
        rows = [r for r in timing if r["project"]==p]
        limited = [r for r in filter_rows if r["project"]==p and r["method"]=="full_pipeline"]
        skipped = sum(r["skipped"] for r in limited)/sum(r["possible"] for r in limited)
        lines.append(f"| {p} | {median(r['native_seconds'] for r in all_runs):.1f} s | "
                     f"{median(r['full_filter_seconds']+r['full_native_seconds'] for r in rows):.1f} s | {formatted(skipped)} |")
    lines += ["", "실제 E2E는 소스에서 문맥을 다시 만드는 시점부터 선택한 mutant의 빌드·테스트가 끝나는 시점까지 측정했다. "
              "전체 방법은 피드백 생성까지 포함한다. 부모 이력 수집과 모델 최초 로딩은 별도로 기록했다.","",
              "| 프로젝트 | 이력 없는 E2E 중앙값 | 전체 방법 E2E 중앙값 | 전체 방법 E2E 합계 |","|---|---:|---:|---:|"]
    for p in PROJECTS:
        rows = [r for r in timing if r["project"]==p]
        lines.append(f"| {p} | {median(r['plain_e2e_seconds'] for r in rows):.1f} s | {median(r['full_e2e_seconds'] for r in rows):.1f} s | {sum(r['full_e2e_seconds'] for r in rows):.1f} s |")
    lines += ["","부모 실행 이력을 처음 준비하는 비용도 측정했다. 아래 시간은 커밋별 부모 버전 준비·빌드·테스트 작업시간 합의 중앙값이다. "
              "토큰은 전체 방법을 모든 커밋에 한 번 적용한 합계다. 선택 에이전트는 A/B 점수를 한 번의 추론으로 계산한다.","",
              "| 프로젝트 | 부모 이력 준비 | mutant 선택 입력 토큰 | 테스트 선택 입력 토큰 | 피드백 입력 / 생성 토큰 |",
              "|---|---:|---:|---:|---:|"]
    for p in PROJECTS:
        rows = [r for r in timing if r["project"]==p]
        parent = median(r["pre_setup_original_seconds"]+r["pre_mutant_seconds"] for r in rows)
        lines.append(f"| {p} | {parent:.1f} s | {sum(r['full_rank_tokens'] for r in rows):,} | "
                     f"{sum(r['full_filter_tokens'] for r in rows):,} | {sum(r['feedback_input_tokens'] for r in rows):,} / "
                     f"{sum(r['feedback_output_tokens'] for r in rows):,} |")
    elapsed = provenance["observed_elapsed"]
    lines += ["", f"처음 수집해 최종 평가에 사용한 관측부터 마지막 재검증까지 {elapsed['from_first_retained_acquisition_seconds']/60:.1f}분이 걸렸다. "
              f"전체 범위로 확장한 뒤의 경과 시간은 {elapsed['from_full_scope_acquisition_seconds']/60:.1f}분이다. "
              f"최종 에이전트와 대조군을 포함한 102개 작업의 경과 시간은 {elapsed['final_campaign_wall_seconds']/60:.1f}분이다. "
              "전체 경과 시간에는 CPU·GPU 병렬 실행과 기록된 검증·재시도 구간이 포함된다."]
    lines += ["","한 테스트에서 현재 mutant의 관측값이 부모 mutant 및 현재 원본 양쪽과 다르고, 같은 후보·테스트를 독립적으로 두 번 실행했을 때 같은 관측값으로 재현된 경우 관련성을 확인했다. "
              "Java 관측값은 테스트 통과·실패이므로 출력이 바뀌어도 테스트가 통과하면 차이를 검출할 수 없다. "
              "타임아웃과 불안정한 관측은 보류로 남겼다.","",
              "커밋별 분모와 제외 내역은 [commits.csv](commits.csv), 단계별 시간과 토큰은 [timing.csv](timing.csv), "
              "필터별 실제 실행과 재사용 오차는 [test_filtering.csv](test_filtering.csv)에 있다. "
              "프롬프트·답변 점수·mutant별 테스트 결과와 실행 로그는 [observations.tar.gz](observations.tar.gz)에 있다. "
              "[선택 지표](mutant_selection.csv), [커밋 단위 비교](paired-comparisons.json), "
              "[실행 환경과 무결성 해시](provenance.json)도 함께 저장했다."]
    (folder/"README.md").write_text("\n".join(lines)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=DEFAULT)
    args=p.parse_args()
    dest=args.output.resolve()
    if dest.exists():
        p.error(f"Result directory exists: {dest}. Use --output for another run.")
    dest.parent.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        staging=Path(tmp)/"export"
        staging.mkdir()
        finish(staging)
        staging.rename(dest)
    print(dest)


if __name__=="__main__":
    main()
