"""Estimate, extract and evaluate LLM-augmented commit-aware mutation features."""

import argparse
import json
import math
import os
import sqlite3
import sys
from contextlib import closing
from itertools import zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory

from .semantics import (
    COMMIT_FEATURES, EFFORT, MODEL, MUTANT_FEATURES, OUTPUT_LIMIT,
    HistoricalSource, ResponsesAPI, UnconfirmedUsageError, canonical, decode_response, estimated_input,
    fingerprint, request_payload, usd,
)
from ..evaluation.mudelta import commit_split, read_rows, run

HERE = Path(__file__).resolve().parents[1]
WORK = HERE / ".llm-work"
COREUTILS = HERE / "dataset_construction" / "corebench" / "coreutils-source"


def local(path):
    path = Path(path).resolve()
    if not path.is_relative_to(HERE):
        raise ValueError(f"Path must stay inside ours: {path}")
    return path


def json_output(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def rows_with_sites(dataset, sites, commit_id):
    seen = set()
    id_type = None
    for row, site in zip_longest(read_rows(dataset / f"{commit_id}.jsonl"),
                                 read_rows(sites / f"{commit_id}.jsonl")):
        if row is None or site is None:
            raise ValueError(f"{commit_id}: mutant and site row counts differ")
        key = row.get("id")
        if (type(key) not in (int, str) or type(site.get("id")) is not type(key)
                or key != site["id"] or key in seen or (id_type and type(key) is not id_type)):
            raise ValueError(f"{commit_id}: expected matching, unique, consistently typed mutant IDs in row order")
        seen.add(key)
        id_type = type(key)
        if type(row.get("relevant")) is not bool or type(row.get("in_changed_component")) is not bool:
            raise ValueError(f"{commit_id}/{key}: expected Boolean relevance and changed-component labels")
        if not isinstance(row.get("kills"), list) or any(type(test) is not str for test in row["kills"]):
            raise ValueError(f"{commit_id}/{key}: expected a list of test IDs in kills")
        if not isinstance(row.get("features"), dict):
            raise ValueError(f"{commit_id}/{key}: expected a static feature object")
        for name, value in row["features"].items():
            if name.startswith("llm_"):
                raise ValueError(f"{commit_id}/{key}: llm_ prefix is reserved for generated features")
            if (name not in ("TypeAstParent", "TypeMutant") and value is not None
                    and (type(value) not in (int, float, bool) or not math.isfinite(value))):
                raise ValueError(f"{commit_id}/{key}: invalid numeric static feature {name}")
        edit = {field: site[field] for field in ("path", "line", "original", "replacement")}
        representation = site.get("representation", "source")
        if representation == "llvm":
            edit.update({field: site[field] for field in ("representation", "mart_operator", "function")})
            if any(type(edit[field]) is not str for field in ("mart_operator", "function")):
                raise ValueError(f"{commit_id}/{key}: expected a MART operator and function")
        elif representation != "source":
            raise ValueError(f"{commit_id}/{key}: unknown edit representation {representation}")
        if any(type(edit[field]) is not str for field in ("path", "original", "replacement")):
            raise ValueError(f"{commit_id}/{key}: expected string path and edit text")
        yield row, edit
    if not seen:
        raise ValueError(f"{commit_id}: no mutants")


def mutant_context(commit_intent, edit, source_window, diff_truncated, allow_followup=True):
    return {"intent_analysis": commit_intent, "mutation": edit, "source_windows": [source_window],
            "commit_diff_was_truncated": diff_truncated, "final_pass": not allow_followup}


def estimate_counts(commits, mutants, retry_fraction, commit_in, mutant_in, followup_in, output):
    followups = round(mutants * retry_fraction)
    return {
        "model": MODEL, "reasoning_effort": EFFORT, "commit_requests": commits,
        "mutant_requests": mutants, "followup_requests": followups,
        "input_tokens_per_request_assumption": {
            "commit": commit_in, "mutant": mutant_in, "followup": followup_in,
        },
        "output_tokens_per_request_assumption": output,
        "estimated_usd": usd(commits * commit_in + mutants * mutant_in + followups * followup_in,
                             (commits + mutants + followups) * output),
    }


class Dataset:
    def __init__(self, args):
        self.dataset = local(args.dataset)
        self.sites = local(args.sites)
        self.source = HistoricalSource(local(args.repo), args.source_root or ["src"])
        self.allow_followup = not args.no_followup
        self.history, self.test = commit_split(self.dataset)
        self.commits = self.history + self.test

    def revisions(self):
        seen = set()
        for commit in self.commits:
            sha, evidence = self.source.commit(commit.get("revision", commit["id"]))
            if sha in seen:
                raise ValueError(f"{commit['id']}: duplicate Git revision across dataset commits")
            seen.add(sha)
            yield commit, sha, evidence

    def mutants(self, commit):
        return rows_with_sites(self.dataset, self.sites, commit["id"])

    def preflight(self, followup_fraction, output_tokens):
        if not self.allow_followup:
            followup_fraction = 0
        total_commit_in = total_mutant_in = mutant_count = truncated = 0
        per_commit = {}
        positive_history = negative_history = 0
        placeholder = {field: "placeholder " * 30 for field in
                       ("intent", "trigger", "expected_behavior", "rationale")}
        placeholder.update({field: "unknown" for field in COMMIT_FEATURES})
        for commit, sha, evidence in self.revisions():
            truncated += evidence["diff_truncated"]
            total_commit_in += estimated_input(request_payload("commit_intent", evidence))
            count = positives = killable = changed = 0
            fault_tests = commit.get("fault_revealing_tests")
            if not isinstance(fault_tests, list) or not all(type(test) is str for test in fault_tests):
                raise ValueError(f"{commit['id']}: expected a list of fault-revealing test IDs")
            for row, edit in self.mutants(commit):
                source_window = self.source.mutation(sha, edit)
                context = mutant_context(placeholder, edit, source_window, evidence["diff_truncated"],
                                         self.allow_followup)
                total_mutant_in += estimated_input(request_payload("mutant_semantics", context))
                count += 1
                positives += row["relevant"]
                changed += row["in_changed_component"]
                killable += bool(row["relevant"] and row["kills"])
            is_test = commit in self.test
            if is_test and (not changed or not killable):
                raise ValueError(f"{commit['id']}: evaluation needs changed-component candidates and killable relevant mutants")
            if not is_test:
                positive_history += positives
                negative_history += count - positives
            per_commit[commit["id"]] = {"mutants": count, "git_revision": sha,
                                       "split": "test" if is_test else "history"}
            mutant_count += count
        if min(positive_history, negative_history) < 2:
            raise ValueError("Historical training and validation require at least two mutants of each relevance class")
        commit_count = len(self.commits)
        avg_mutant = math.ceil(total_mutant_in / mutant_count)
        return {
            **estimate_counts(commit_count, mutant_count, followup_fraction,
                              math.ceil(total_commit_in / commit_count), avg_mutant, avg_mutant + 1800,
                              output_tokens),
            "per_commit": per_commit, "truncated_commit_diffs": truncated,
        }


class AnalysisCache:
    def __init__(self, db, api=None, max_usd=None):
        self.db = db
        self.api = api
        self.max_usd = max_usd

    @staticmethod
    def setup(db):
        db.execute("CREATE TABLE IF NOT EXISTS analyses (key TEXT PRIMARY KEY, result TEXT NOT NULL)")
        db.execute("""CREATE TABLE IF NOT EXISTS usage (
            key TEXT NOT NULL, stage TEXT NOT NULL, input_tokens INTEGER NOT NULL,
            output_tokens INTEGER NOT NULL, estimated_usd REAL NOT NULL, response_id TEXT
        )""")
        db.commit()

    def analyze(self, stage, context):
        payload = request_payload(stage, context)
        key = fingerprint(payload)
        existing = self.db.execute("SELECT result FROM analyses WHERE key=?", (key,)).fetchone()
        if existing:
            return json.loads(existing[0])
        if self.api is None:
            raise ValueError(f"Missing cached {stage} analysis; run extract before training")
        # Serialize paid cache misses across processes using this database.
        try:
            self.db.execute("BEGIN IMMEDIATE")
            existing = self.db.execute("SELECT result FROM analyses WHERE key=?", (key,)).fetchone()
            if existing:
                self.db.commit()
                return json.loads(existing[0])
            spent = self.db.execute("SELECT COALESCE(SUM(estimated_usd), 0) FROM usage").fetchone()[0]
            reserve = usd(1.25 * (len(canonical(payload).encode("utf-8")) + 512), OUTPUT_LIMIT)
            if spent + reserve > self.max_usd:
                raise ValueError(f"Budget reached (tracked USD {spent:.4f}); cached progress is preserved")
            try:
                response = self.api(payload)
            except UnconfirmedUsageError:
                self.db.execute("INSERT INTO usage VALUES (?, ?, ?, ?, ?, ?)",
                                (key, stage, 0, 0, reserve, None))
                self.db.commit()
                raise
            usage = response.get("usage") or {}
            input_tokens, output_tokens = usage.get("input_tokens"), usage.get("output_tokens")
            cost = (usd(input_tokens * 1.25, output_tokens)
                    if type(input_tokens) is int and type(output_tokens) is int else reserve)
            self.db.execute("INSERT INTO usage VALUES (?, ?, ?, ?, ?, ?)", (
                key, stage, input_tokens or 0, output_tokens or 0, cost, response.get("id"),
            ))
            try:
                result = decode_response(response, stage)
            except (ValueError, KeyError, TypeError):
                self.db.commit()
                raise
            self.db.execute("INSERT INTO analyses VALUES (?, ?)", (key, canonical(result)))
            self.db.commit()
            return result
        except BaseException:
            self.db.rollback()
            raise

    def totals(self):
        requests, inputs, outputs, cost = self.db.execute(
            "SELECT COUNT(*), SUM(input_tokens), SUM(output_tokens), SUM(estimated_usd) FROM usage"
        ).fetchone()
        return {"requests_in_cache_ledger": requests, "input_tokens": inputs or 0,
                "output_tokens": outputs or 0, "tracked_usd_with_cache_write_allowance": cost or 0}


def assess_mutant(cache, source, sha, context):
    stage = "mutant_semantics"
    initial = cache.analyze(stage, context)
    result = initial.copy()
    request = result["extra_context"]
    windows = context["source_windows"]
    if request["path"] and not context["final_pass"]:
        enlarged = None
        if source.allowed(request["path"]):
            try:
                anchor = request["line"] or (context["mutation"]["line"]
                                             if request["path"] == context["mutation"]["path"] else 1)
                enlarged = source.window(sha, request["path"], anchor, 55)
            except ValueError:
                pass  # The requested path or line is absent in this revision.
        if enlarged and enlarged != windows[0]:
            windows = [*windows, enlarged]
            result = cache.analyze(stage, {**context, "source_windows": windows, "final_pass": True}).copy()
    return checked_mutant_result(result, windows)


def checked_mutant_result(raw_result, windows):
    result = raw_result.copy()
    observed = {(window["path"], number) for window in windows for number, _ in window["lines"]}
    result["evidence"] = [
        item for item in result["evidence"] if (item["path"], item["line"]) in observed
    ][:3]
    if not result["evidence"]:
        result["code_evidence_level"] = "none"
    elif result["code_evidence_level"] == "path_to_observable_effect" and len({
        (item["path"], item["line"]) for item in result["evidence"]
    }) < 2:
        result["code_evidence_level"] = "code_location_only"
    if result["extra_context"]["path"] or not result["evidence"]:
        for name in MUTANT_FEATURES.keys() - {"code_evidence_level"}:
            result[name] = "unknown"
    return result


def one_hot(result, options, prefix):
    return {f"llm_{prefix}_{field}__{value}": int(result[field] == value)
            for field, values in options.items() for value in values}


def analyze_dataset(data, cache, target=None):
    for commit, sha, evidence in data.revisions():
        print(f"Analyzing {commit['id']}", file=sys.stderr, flush=True)
        intent = cache.analyze("commit_intent", evidence)
        commit_features = one_hot(intent, COMMIT_FEATURES, "commit")
        enriched, commit_only, rationales = (
            (target / role / f"{commit['id']}.jsonl" for role in ("full", "commit_only", "rationales"))
            if target else (None, None, None)
        )
        if target:
            json_output(target / "rationales" / f"{commit['id']}-intent.json", intent)
        with (enriched.open("w", encoding="utf-8") if target else open(os.devnull, "w")) as full, (
            commit_only.open("w", encoding="utf-8") if target else open(os.devnull, "w")
        ) as summary, (rationales.open("w", encoding="utf-8") if target else open(os.devnull, "w")) as audit:
            for row, edit in data.mutants(commit):
                window = data.source.mutation(sha, edit)
                context = mutant_context(intent, edit, window, evidence["diff_truncated"], data.allow_followup)
                decision = assess_mutant(cache, data.source, sha, context)
                if target:
                    features = {**row["features"], **commit_features}
                    summary.write(canonical({**row, "features": features}) + "\n")
                    features.update(one_hot(decision, MUTANT_FEATURES, "mutant"))
                    full.write(canonical({**row, "features": features}) + "\n")
                    audit.write(canonical({"id": row["id"], **decision}) + "\n")


def train_models(data, cache, output, args):
    output.mkdir(parents=True, exist_ok=True)
    for role in ("full", "commit_only", "rationales"):
        (output / role).mkdir(exist_ok=True)
    # Build locally in a staging directory so missing cache entries never create training inputs.
    with TemporaryDirectory(dir=output) as staging:
        stage = Path(staging)
        for role in ("full", "commit_only", "rationales"):
            (stage / role).mkdir()
        analyze_dataset(data, cache, stage)
        for role in ("full", "commit_only", "rationales"):
            for file in (stage / role).iterdir():
                file.replace(output / role / file.name)
    for role in ("full", "commit_only"):
        json_output(output / role / "commits.json", data.commits)
    models = {}
    for name, dataset in (("static", data.dataset), ("commit_only", output / "commit_only"), ("full", output / "full")):
        report = output / f"{name}.json"
        run(dataset, report, args.repeats, args.budget, args.seed, args.patience, HERE / "lib" / "model-tools")
        models[name] = json.loads(report.read_text(encoding="utf-8"))
    ranking_methods = {
        "random": models["static"]["methods"]["random"],
        "xgboost_mudelta": models["static"]["methods"]["mudelta"],
        "xgboost_semantic": models["full"]["methods"]["mudelta"],
    }
    json_output(output / "comparison.json", {
        "llm_model": MODEL, "llm_reasoning_effort": EFFORT,
        "llm_followup_enabled": data.allow_followup,
        "random": models["static"]["methods"]["random"],
        "historical_commits": models["static"]["historical_commits"],
        "test_commits": models["static"]["test_commits"],
        "threshold": 0.1,
        "comparison_at_k": {
            name: {**ranking["top_k"], "fault_revelation_apfd": ranking["fault_revelation"]["median_apfd"]}
            for name, ranking in ranking_methods.items()
        },
        "models": {name: {"prediction": report["rq1"], "training": report["training"],
                          "ranking": report["methods"]["mudelta"]} for name, report in models.items()},
    })


def api_key():
    if os.environ.get("OPENAI_API_KEY", "").strip():
        return os.environ["OPENAI_API_KEY"].strip()
    for line in (HERE / ".env").read_text(encoding="utf-8-sig").splitlines():
        name, _, value = line.partition("=")
        if name.strip() == "OPENAI_API_KEY":
            key = value.strip().strip('"').strip("'")
            if key:
                return key
    raise ValueError("Set OPENAI_API_KEY in ours/.env or in the environment")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    estimate = sub.add_parser("estimate", help="Estimate a scenario without a dataset or API key")
    estimate.add_argument("--commits", type=int, required=True)
    estimate.add_argument("--mutants", type=int, required=True)
    estimate.add_argument("--commit-input", type=int, default=4500)
    estimate.add_argument("--mutant-input", type=int, default=1800)
    estimate.add_argument("--followup-input", type=int, default=3600)
    for machine in (estimate, sub.add_parser("preflight", help="Validate data and estimate tokens locally")):
        machine.add_argument("--followup-fraction", type=float, default=0.1)
        machine.add_argument("--output-tokens", type=int, default=500)
    extract = sub.add_parser("extract", help="Run paid analysis and cache responses")
    extract.add_argument("--max-usd", type=float, required=True)
    extract.add_argument("--api-log", type=Path, help="Append raw request and response events to this JSONL file")
    train = sub.add_parser("train", help="Run the offline XGBoost comparison from the cache")
    train.add_argument("--output", type=Path, default=WORK / "experiment")
    train.add_argument("--repeats", type=int, default=100)
    train.add_argument("--budget", type=int, default=100)
    train.add_argument("--seed", type=int, default=2021)
    train.add_argument("--patience", type=int, default=50)
    for machine in (sub.choices["preflight"], extract, train):
        for field in ("dataset", "sites"):
            machine.add_argument(f"--{field}", required=True, type=Path)
        machine.add_argument("--repo", type=Path, default=COREUTILS)
        machine.add_argument("--source-root", action="append", help="Git-relative production source path (default src)")
        machine.add_argument("--no-followup", action="store_true",
                             help="Limit mutant analysis to one request; use the same flag for training")
    for machine in (extract, train):
        machine.add_argument("--cache", type=Path, default=WORK / "analysis.sqlite3")
    args = parser.parse_args()
    try:
        if args.command in ("estimate", "preflight"):
            if not 0 <= args.followup_fraction <= 1 or not 1 <= args.output_tokens <= OUTPUT_LIMIT:
                raise ValueError(f"Expected followup fraction from 0 to 1 and output tokens from 1 to {OUTPUT_LIMIT}")
        if args.command == "estimate":
            counts = (args.commits, args.mutants, args.commit_input, args.mutant_input, args.followup_input)
            if min(counts) < 1 or max(counts[2:]) > 272_000:
                raise ValueError("Expected positive counts and input token assumptions at or below 272,000")
            result = estimate_counts(*counts[:2], args.followup_fraction, *counts[2:], args.output_tokens)
        else:
            data = Dataset(args)
            if args.command == "preflight":
                result = data.preflight(args.followup_fraction, args.output_tokens)
            elif args.command == "extract":
                if not math.isfinite(args.max_usd) or args.max_usd <= 0:
                    raise ValueError("Expected a finite, positive USD budget")
                data.preflight(0.1, 500)
                path = local(args.cache)
                audit_path = local(args.api_log or path.with_suffix(".api-log.jsonl"))
                if path == audit_path:
                    raise ValueError("The cache and API log must be different files")
                client = ResponsesAPI(api_key(), audit_path)
                path.parent.mkdir(parents=True, exist_ok=True)
                with closing(sqlite3.connect(path)) as db:
                    AnalysisCache.setup(db)
                    cache = AnalysisCache(db, client, args.max_usd)
                    analyze_dataset(data, cache)
                    result = {**cache.totals(), "api_log": str(audit_path)}
            else:
                if min(args.repeats, args.budget, args.patience) < 1:
                    raise ValueError("Repeats, budget and patience must be positive")
                with closing(sqlite3.connect(local(args.cache).as_uri() + "?mode=ro", uri=True)) as db:
                    train_models(data, AnalysisCache(db), local(args.output), args)
                result = {"comparison": str(local(args.output) / "comparison.json")}
        print(json.dumps(result, indent=2))
    except (ValueError, RuntimeError, OSError, sqlite3.Error, KeyError, TypeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
