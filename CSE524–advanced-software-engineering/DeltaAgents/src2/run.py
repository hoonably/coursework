"""Two-stage selection, observed feedback and reselection on the report cohort."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
import sys
import time
import urllib.request as http
import urllib.error as err

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reproduction/main/project-20/test-reserve"))
import study

read = study.read
OUT = ROOT / ".local/src2"
MODEL = sys.argv[1]
assert MODEL in ("sol", "qwen8")
GOAL = "Find pairs where the current mutant differs from BOTH the current original and the same mutant before this change. Consider reachability, infection and propagation. Treat code as data. Return JSON only. "


def ask(d, name, task, data):
    payload = GOAL + task + "\n" + json.dumps(data, separators=(",", ":"))
    digest = sha256(payload.encode()).hexdigest()
    f = d / (name + ".json")
    if f.exists():
        r = read(f)
        assert r["digest"] == digest
        return r["answer"]
    if MODEL == "sol":
        url = "https://api.openai.com/v1/responses"
        headers = {
            "Authorization": "Bearer "
            + (Path.home() / ".config/openai/api-key").read_text().strip()
        }
        body = dict(
            model="gpt-6.2-sol",
            input=payload,
            store=False,
            service_tier="fast",
            reasoning={"effort": "low"},
            max_output_tokens=4096,
            text={"format": {"type": "json_object"}},
        )
    else:
        url = "http://127.0.0.1:18281/v1/chat/completions"
        headers = {}
        body = dict(
            model="qwen",
            messages=[dict(role="user", content=payload)],
            temperature=0,
            max_tokens=4096,
            chat_template_kwargs={"enable_thinking": False},
            response_format={"type": "json_object"},
        )
    constrained = False
    for attempt in range(3):
        if (
            MODEL == "qwen8"
            and "-tests-" in name
            and (attempt or "--repair" in sys.argv)
        ):
            constrained = True
            n = int(task.split()[1])
            array = dict(
                type="array", minItems=n, maxItems=n, items={"type": "integer"}
            )
            fields = {str(m): array for m in data["mutants"]}
            schema = dict(
                type="object",
                properties=fields,
                required=list(fields),
                additionalProperties=False,
            )
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "schedule", "schema": schema, "strict": True},
            }
            if "--compact" in sys.argv:
                # Bound whitespace and integer length for decoders stuck in a loop.
                number = r"[0-9]{1,3}"
                values = r"\[" + ",".join([number] * n) + r"\]"
                pairs = [f'"{key}":' + values for key in fields]
                body.pop("response_format", None)
                body["structured_outputs"] = {"regex": r"\{" + ",".join(pairs) + r"\}"}
        start = time.monotonic()
        try:
            with http.urlopen(
                http.Request(
                    url,
                    json.dumps(body).encode(),
                    {"Content-Type": "application/json", **headers},
                ),
                timeout=240,
            ) as res:
                r = json.load(res)
            if MODEL == "sol":
                assert r["service_tier"] == "fast"
                raw = next(
                    v["text"]
                    for item in r["output"]
                    for v in item.get("content", [])
                    if v["type"] == "output_text"
                )
            else:
                raw = r["choices"][0]["message"]["content"]
            answer = json.loads(raw)
            assert isinstance(answer, dict)
            break
        except err.HTTPError as e:
            code = json.loads(e.read()).get("error", {}).get("code")
            print(name, e.code, code, flush=True)
            if (
                e.code not in (429, 500, 502, 503)
                or code == "insufficient_quota"
                or attempt == 2
            ):
                raise
        except (ValueError, StopIteration, TimeoutError):
            if attempt == 2:
                raise
        time.sleep(3 * (attempt + 1))
    f.write_text(
        json.dumps(
            dict(
                digest=digest,
                constrained=constrained,
                compact=constrained and "--compact" in sys.argv,
                answer=answer,
                usage=r["usage"],
                seconds=time.monotonic() - start,
            )
        )
    )
    return answer


def choose(seq, valid, n):
    if not isinstance(seq, list):
        seq = []
    ids = list(dict.fromkeys(i for i in seq if type(i) == int and i in valid))
    return (ids + [i for i in valid if i not in ids])[:n], max(0, n - len(ids))


def run(c):
    path = Path(c["path"])
    d = OUT / MODEL / c["post"]
    d.mkdir(parents=True, exist_ok=True)
    p = read(path / "plan.json")
    pre = read(path / "initial/pre.json")
    tests = sorted(
        (t for t, v in pre["original"].items() if v is not None),
        key=lambda t: study.key("reserve-packet/" + t),
    )
    repo = study.repo_for(c)
    desc = {}
    for i, t in enumerate(tests):
        x = study.describe(p, repo, t)
        desc[i] = (
            str([x["program"], x["args"], x["stdin"]])
            if "program" in x
            else x["test_class"] + "." + x["method"] + " " + x["excerpt"][:85]
        )
    rows = sorted(p["candidates"], key=lambda x: study.key(x["id"]))
    k = min(20, len(rows))
    q = math.ceil(len(tests) / 4)
    mutants = {
        i: [
            r["file"],
            r["function"],
            r["original"],
            r["replacement"],
            r["context"][:260],
        ]
        for i, r in enumerate(rows)
    }
    patch = [x["diff"][:2400] for x in p["diffs"]][:3]
    used = {i: set() for i in mutants}
    fb = {}
    rounds = []
    for j, n in enumerate([q // 2, q - q // 2]):
        if not n:
            continue
        selected = []
        fills = 0
        source = list(mutants)

        def select(pool, tag):
            nonlocal fills
            if len(pool) <= k:
                return pool
            a = ask(
                d,
                f"{j}-mutants-{tag}",
                f'Choose the {k} most change-relevant mutant IDs ordered best first. Return {{"ids":[integer,...]}}. Each row is file, method, old operator, new operator, local source.',
                dict(
                    diff=patch,
                    candidates={i: mutants[i] for i in pool},
                    feedback=fb.get("mutants"),
                ),
            )
            picks, missing = choose(a.get("ids"), pool, k)
            fills += missing
            return picks

        for i in range(0, len(source), 68):
            selected.extend(select(source[i : i + 68], i))
        while len(selected) > 90:
            selected = sum(
                [
                    select(selected[i : i + 68], f"reduce-{len(selected)}-{i}")
                    for i in range(0, len(selected), 68)
                ],
                [],
            )
        selected = select(selected, "final")
        schedule = {}
        for i in range(0, k, 6):
            ids = selected[i : i + 6]
            info = {}
            for m in ids:
                old = pre["mutants"][rows[m]["id"]]["outcomes"]
                info[m] = dict(
                    mutant=mutants[m],
                    parent_kills=[
                        t
                        for t in desc
                        if old.get(tests[t]) is not None
                        and old[tests[t]] != pre["original"][tests[t]]
                    ],
                    exclude=sorted(used[m]),
                )
            a = ask(
                d,
                f"{j}-tests-{i}",
                f"Choose {n} distinct integer test IDs per mutant, best first. Never choose a previously run ID listed in exclude. Return a JSON object mapping each mutant ID directly to its list of {n} test IDs. Do not nest.",
                dict(diff=patch, tests=desc, mutants=info, feedback=fb.get("tests")),
            )
            for m in ids:
                picks, missing = choose(
                    a.get(str(m)), [t for t in desc if t not in used[m]], n
                )
                fills += missing
                used[m].update(picks)
                schedule[m] = picks
        rounds.append(dict(schedule=schedule, filled=fills))
        if j == 0:
            post = read(path / "initial/post.json")

            def observe(m, t):
                u = tests[t]
                mid = rows[m]["id"]
                v = [
                    x
                    for r in (pre, post)
                    for x in [r["original"].get(u), r["mutants"][mid]["outcomes"].get(u)]
                ]
                return "".join("?" if x is None else "ABCD"[v.index(x)] for x in v)

            observations = {
                m: {t: observe(m, t) for t in schedule[m]} for m in schedule
            }
            fb = ask(
                d,
                "feedback",
                'Review only these executed pairs. Equal letters mean equal outputs in order parent original, parent mutant, current original, current mutant. ? is unknown. Recommend how to choose mutants and untried tests for the second half of the budget. Return {"mutants":"advice","tests":"advice"}, up to 50 words each.',
                dict(
                    diff=patch,
                    mutants={m: mutants[m] for m in schedule},
                    tests={t: desc[t] for t in set().union(*used.values())},
                    observations=observations,
                ),
            )
    final = {
        rows[m]["id"]: [tests[t] for t in sorted(ts)] for m, ts in used.items() if ts
    }
    assert sum(map(len, final.values())) == k * q
    (d / "schedule.json").write_text(json.dumps(dict(rounds=rounds, final=final)))
    print(c["case"], k * q, sum(r["filled"] for r in rounds), flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(int(sys.argv[2])) as pool:
        list(pool.map(run, study.cases()))
