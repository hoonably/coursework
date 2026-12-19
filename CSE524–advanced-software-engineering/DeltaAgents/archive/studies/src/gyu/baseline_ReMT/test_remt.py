import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from remt import Version, dangerous_paths, run


def edge(source, target, kind="normal", site=None):
    return dict(id=f"{source}-{target}", source=source, target=target,
                label=target, kind=kind, site=site)


def mutant(node, replacement="0"):
    return dict(node=node, operator="replace", location="0", replacement=replacement)


class ReMTTest(unittest.TestCase):
    def test_cli_dispatches_runner_and_reports_matrix(self):
        data = dict(current=dict(
            nodes={"r": "root", "m": "mutation"},
            edges=[edge("r", "m")],
            tests={"test": dict(root="r", trace=["r-m"])},
            mutants={"mutant": mutant("m")},
        ))
        directory = Path(__file__).resolve().parent
        with TemporaryDirectory(dir=directory) as temp:
            input_path = Path(temp) / "input.json"
            input_path.write_text(json.dumps(data), encoding="utf-8")
            runner_path = Path(temp) / "runner.py"
            runner_path.write_text(
                'import json, sys\n'
                'assert json.load(sys.stdin) == {"mutant": "mutant", "test": "test"}\n'
                'print("K")\n',
                encoding="utf-8",
            )
            result = subprocess.run(
                [sys.executable, str(directory / "remt.py"), str(input_path),
                 "--runner", sys.executable, str(runner_path)],
                check=True, capture_output=True, text=True, timeout=15,
            )
        self.assertEqual(json.loads(result.stdout), {
            "matrix": {"mutant": {"test": "K"}},
            "executed": 1, "reused": 0, "uncovered": 0, "killed": 1,
        })

    def test_cfl_keeps_calls_and_returns_in_the_same_context(self):
        graph = Version(dict(
            nodes={name: name for name in "absmerxd"},
            edges=[
                edge("a", "s", "call", "a"), edge("b", "s", "call", "b"),
                edge("s", "m"), edge("m", "e"),
                edge("e", "r", "return", "a"), edge("e", "x", "return", "b"),
                edge("r", "d"),
            ],
            tests={}, mutants={},
        ))
        query = dangerous_paths(graph, {"r-d"}, set())
        self.assertEqual(query("a"), set("asmer"))
        self.assertEqual(query("b"), set())

        query = dangerous_paths(graph, {"e-r"}, set())
        self.assertEqual(query("a"), set("asme"))
        self.assertEqual(query("b"), set())

    def test_cfl_handles_recursive_calls(self):
        graph = Version(dict(
            nodes={name: name for name in "asmexd"},
            edges=[
                edge("a", "s", "call", "outer"), edge("s", "m"),
                edge("m", "s", "call", "recursive"), edge("s", "e"),
                edge("e", "e", "return", "recursive"),
                edge("e", "x", "return", "outer"), edge("x", "d"),
            ],
            tests={}, mutants={},
        ))
        query = dangerous_paths(graph, {"x-d"}, set())
        self.assertEqual(query("a"), set("asmex"))

    def test_reuse_coverage_and_reruns_match_a_fresh_run(self):
        nodes = {name: name for name in ("root", "skip", "before", "m", "end", "alt")}
        edges = [
            edge("root", "skip"), edge("root", "before"), edge("root", "m"),
            edge("before", "m"), edge("m", "end"), edge("before", "alt"),
        ]
        tests = {
            "stable": dict(root="root", trace=["root-m", "m-end"]),
            "changed": dict(root="root", trace=["root-before", "before-m", "m-end"]),
            "uncovered": dict(root="root", trace=["root-skip"]),
        }
        old = Version(dict(nodes=nodes, edges=edges, tests=tests, mutants={"old": mutant("m")}))
        current = Version(dict(
            nodes={**nodes, "before": "edited"},
            edges=edges,
            tests={**tests, "new": tests["stable"]},
            mutants={"mapped": mutant("m"), "new": mutant("m", "1")},
        ))
        history = {"old": {"stable": "K", "changed": "K"}}
        outcome = lambda mutant_id, test: "K" if test == "stable" else "N"
        fresh = run(current, outcome)
        result = run(current, outcome, old=old, history=history)
        self.assertEqual(result["matrix"], fresh["matrix"])
        self.assertEqual((result["reused"], result["executed"], result["uncovered"]), (1, 5, 2))

        partial = run(current, outcome, old=old, history=history, partial=True, mtp=True)
        self.assertEqual(partial["matrix"]["mapped"]["changed"], "U")
        self.assertEqual(partial["executed"], 1)

    def test_mtp_uses_history_before_coverage_count(self):
        nodes = {"r": "root", "m": "mutation", "x": "old"}
        edges = [edge("r", "m"), edge("m", "m"), edge("m", "x")]
        tests = {
            "once": dict(root="r", trace=["r-m", "m-x"]),
            "twice": dict(root="r", trace=["r-m", "m-m", "m-x"]),
            "historical": dict(root="r", trace=["r-m", "m-x"]),
        }
        old = Version(dict(nodes=nodes, edges=edges, tests=tests, mutants={"old": mutant("m")}))
        current = Version(dict(
            nodes={**nodes, "x": "new"}, edges=edges, tests=tests, mutants={"new": mutant("m")},
        ))
        calls = []

        def execute(mutant_id, test):
            calls.append(test)
            return "K" if test == "twice" else "N"

        result = run(current, execute, old=old, history={"old": {"historical": "K"}},
                     partial=True, mtp=True)
        self.assertEqual(calls, ["historical", "twice"])
        self.assertEqual(result["matrix"]["new"], {"once": "U", "twice": "K", "historical": "N"})


if __name__ == "__main__":
    unittest.main()
