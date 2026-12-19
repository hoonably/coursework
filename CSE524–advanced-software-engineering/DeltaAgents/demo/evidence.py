"""Read the tracked reference observations and fixed-filter receipts for the demo."""

import gzip
import json
from math import isclose
from pathlib import Path
import tarfile


ROOT = Path(__file__).resolve().parents[1]
DATASET = Path("datasets/cohort-50")
MANIFEST = DATASET / "manifest.json"
FILTER = Path("archive/studies/docs/final-evaluation/fixed-filter-50")
RECEIPTS = FILTER / "filter-receipts.json.gz"
PUBLISHED = FILTER / "results.json"
BUDGETS = (5, 10, 25)
METHODS = {
    "hash_only": "Fixed test-ID hash",
    "qwen8_code": "Qwen3-8B, code only",
    "lexical": "Option/identifier overlap",
    "kill_reach": "Parent kill/reach",
}
DEMO_CASES = (
    (
        "coreutils-12",
        "Coreutils-12",
        "7380cf792aa35b9328519c5f374036d5260704cb",
        "15ee412c7972e3a4",
        "cut/049 --complement -c 1",
        "fingerprint",
    ),
    (
        "commons-cli-37",
        "Commons CLI-37",
        "1bf9e6c551b6a2e7d37291673a1ff77c338ce131",
        "61fb93cfb28c52cd",
        "org.apache.commons.cli.DefaultParserTest#testStopBursting",
        "junit",
    ),
)
DEFAULT_INPUTS = {
    # cli_cases.observe enumerates each argument list with the four TEXT values.
    "coreutils-12": {
        "argv": ["cut", "--complement", "-c", "1"],
        "stdin": "abc\ndef\n",
        "parser_token": None,
        "source": "src/history_selection/cli_cases.py",
    },
    "commons-cli-37": {
        "argv": None,
        "stdin": None,
        "parser_token": "-azc",
        "source": "demo/README.md",
    },
}


def _read_case(archive, directory, name):
    with archive.extractfile(f"{directory}/{name}.json") as stream:
        return json.load(stream)


def _outcomes(parent, child, mutant, test):
    return {
        "parent_original": parent["original"].get(test),
        "parent_mutant": parent["mutants"][mutant]["outcomes"].get(test),
        "child_original": child["original"].get(test),
        "child_mutant": child["mutants"][mutant]["outcomes"].get(test),
    }


def _is_witness(initial, repeat):
    return (
        None not in initial.values()
        and initial == repeat
        and initial["child_mutant"] != initial["child_original"]
        and initial["child_mutant"] != initial["parent_mutant"]
    )


def _replay(registered, mutant, method, label, by_test, eligible):
    schedule = registered["schedules"][method][mutant]
    if (
        len(schedule) != (len(eligible) + 3) // 4
        or len(set(schedule)) != len(schedule)
        or not set(schedule) <= eligible
    ):
        raise ValueError(f"Invalid recorded schedule for {mutant}/{method}")

    native = registered["observations"][method]
    recorded_mutant = native["mutants"][mutant]["outcomes"]
    if recorded_mutant.keys() - set(schedule):
        raise ValueError(f"Recorded mutant outcomes outside schedule for {mutant}/{method}")

    outcomes = {}
    for test in schedule:
        child_original = native["original"].get(test)
        child_mutant = recorded_mutant.get(test)
        reference = by_test[test]["reference"]
        outcomes[test] = {
            "child_original": child_original,
            "child_mutant": child_mutant,
            "reproduced_witness": (
                by_test[test]["witness"]
                and child_original == reference["child_original"]
                and child_mutant == reference["child_mutant"]
            ),
        }

    budgets = {}
    for percent in BUDGETS:
        prefix = schedule[: (len(eligible) * percent + 99) // 100]
        budgets[str(percent)] = {
            "scheduled": len(prefix),
            "reference_witnesses": [test for test in prefix if by_test[test]["witness"]],
            "reproduced_witnesses": [
                test for test in prefix if outcomes[test]["reproduced_witness"]
            ],
        }
    return {"label": label, "schedule": schedule, "outcomes": outcomes, "budgets": budgets}


def _timing(registered, published, eligible_count):
    selected = len(registered["chosen"])
    if published["chosen"] != selected:
        raise ValueError(f"Selected mutant count disagrees for {published['uid']}")
    scheduled = selected * ((eligible_count + 3) // 4)
    ranking = registered["ranking_seconds"]
    methods = {}
    for method in METHODS:
        arm = published["arms"][method]
        decision, native, total = (
            arm["filter_wall_seconds"], arm["native_wall_seconds"], arm["total_wall_seconds"]
        )
        if (
            arm != registered["arms"][method]
            or arm["scheduled"] != scheduled
            or not isclose(ranking + decision + native, total)
        ):
            raise ValueError(f"Archived timing disagrees for {published['uid']}/{method}")
        methods[method] = {
            "ranking_seconds": ranking,
            "filter_wall_seconds": decision,
            "native_wall_seconds": native,
            "total_wall_seconds": total,
            "scheduled_pairs": scheduled,
        }
    return {
        "budget_percent": 25,
        "selected_mutants": selected,
        "scope": "Archived wall time for all selected mutants in this commit",
        "methods": methods,
    }


def _case(archive, archive_path, entry, registered, published, spec):
    case_id, title, commit, mutant, default_test, outcome_type = spec
    directory = entry["path"]
    plan = _read_case(archive, directory, "plan")
    change = _read_case(archive, directory, "evidence")
    label = _read_case(archive, directory, "labels")[mutant]
    initial_pre = _read_case(archive, directory, "initial/pre")
    initial_post = _read_case(archive, directory, "initial/post")
    repeat_pre = _read_case(archive, directory, "repeat/pre")
    repeat_post = _read_case(archive, directory, "repeat/post")

    if plan["post"] != commit or mutant not in registered["chosen"]:
        raise ValueError(f"Demo case does not match the registered evaluation for {case_id}")
    mutation = next(candidate for candidate in plan["candidates"] if candidate["id"] == mutant)
    eligible = {
        test for test, outcome in initial_pre["original"].items() if outcome is not None
    }
    witnesses = set(label["witnesses"])

    rows = {}
    for test in sorted(initial_pre["original"]):
        reference = _outcomes(initial_pre, initial_post, mutant, test)
        repeat = _outcomes(repeat_pre, repeat_post, mutant, test)
        rows[test] = {
            "id": test,
            "eligible": test in eligible,
            "witness": test in witnesses,
            "reference": reference,
            "repeat": repeat,
        }
    rows[default_test]["input"] = DEFAULT_INPUTS[case_id]

    stable_witnesses = {
        test for test, row in rows.items() if _is_witness(row["reference"], row["repeat"])
    }
    if label["relevant"] is not True or stable_witnesses != witnesses or default_test not in witnesses:
        raise ValueError(f"Archived reference disagrees with the witness labels for {case_id}")

    return {
        "id": case_id,
        "title": title,
        "project": plan["project"],
        "case_id": plan["case"],
        "parent_commit": plan["pre"],
        "child_commit": commit,
        "mutant_id": mutant,
        "parent_rank": registered["chosen"].index(mutant) + 1,
        "parent_selected_count": len(registered["chosen"]),
        "parent_kills": sum(
            row["reference"]["parent_mutant"] is not None
            and row["reference"]["parent_mutant"] != row["reference"]["parent_original"]
            for row in rows.values()
            if row["eligible"]
        ),
        "mutation": mutation,
        "change": {**change, "test_diff": change.get("test_diff")},
        "default_test": default_test,
        "outcome_type": outcome_type,
        "tests": list(rows.values()),
        "witness_ids": label["witnesses"],
        "timing_25": _timing(registered, published, len(eligible)),
        "methods": {
            method: _replay(registered, mutant, method, label, rows, eligible)
            for method, label in METHODS.items()
        },
        "sources": {
            "manifest": MANIFEST.as_posix(),
            "archive": archive_path.as_posix(),
            "archive_member_root": directory,
            "plan": f"{directory}/plan.json",
            "change": f"{directory}/evidence.json",
            "witnesses": f"{directory}/labels.json",
            "initial_parent": f"{directory}/initial/pre.json",
            "initial_child": f"{directory}/initial/post.json",
            "repeat_parent": f"{directory}/repeat/pre.json",
            "repeat_child": f"{directory}/repeat/post.json",
            "receipts": RECEIPTS.as_posix(),
            "receipt_commit": commit,
            "native_timings": PUBLISHED.as_posix(),
            "protocol": (FILTER / "README.md").as_posix(),
        },
    }


def cases():
    """Return JSON-ready traces without invoking a model or running subjects.

    The four-way reference table exposes both archived executions. Method
    outcomes contain the actual child-run pair for each scheduled mutant test.
    Each arm also executed an original child baseline over the test inventory.
    A method's 25% schedule is its full recorded order and smaller budgets
    replay prefixes. Tests beyond those schedules have no stored policy rank.
    """
    manifest = json.loads((ROOT / MANIFEST).read_bytes())
    entries = {case["post"]: case for case in manifest["cases"]}
    published = {case["uid"]: case for case in json.loads((ROOT / PUBLISHED).read_bytes())["cases"]}
    archive_path = DATASET / manifest["archive"]["path"]
    with gzip.open(ROOT / RECEIPTS, "rt", encoding="utf-8") as stream:
        registered = json.load(stream)
    with tarfile.open(ROOT / archive_path) as archive:
        return [
            _case(archive, archive_path, entries[spec[2]], registered[spec[2]], published[spec[2]], spec)
            for spec in DEMO_CASES
        ]
