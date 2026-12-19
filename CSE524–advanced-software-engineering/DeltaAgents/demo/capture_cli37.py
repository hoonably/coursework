"""Capture the test fixture and Java short-circuit decisions for the offline lesson.

Run with JDK 17. Only temporary copies are instrumented. The standard live
endpoint and study runs use the uninstrumented sources.
"""
import json
import os
from pathlib import Path

from live import run_cli37


def excerpt(text, numbers):
    lines = text.splitlines()
    return {str(n): lines[n - 1].strip() for n in numbers}


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one CLI-37 source location for {old!r}")
    return text.replace(old, new)


class Capture:
    def prepare(self, work, test, runner, case):
        fixture = test.with_name("ParserTestCase.java").read_text()
        method = case["default_test"].split("#")[1]
        if method in test.read_text() or method not in fixture.splitlines()[881]:
            raise ValueError("The featured test is no longer inherited as expected")
        self.record = {
            "parent": case["parent_commit"], "child": case["child_commit"],
            "fixture": excerpt(fixture, [882, 884, 886, 887, 888, 891]),
            "runs": {},
        }
        # MethodSuite normally emits only PASS/FAIL. Keep the first project frame too.
        copy = work / runner.name
        copy.write_text(replace_once(runner.read_text(), "boolean infrastructure =", """
                for (Failure f : run.getFailures()) {
                    Throwable ex = f.getException();
                    StackTraceElement top = ex.getStackTrace()[0];
                    System.out.println("CLI37 exception " + ex.getClass().getSimpleName());
                    System.out.println("CLI37 location " + top.getFileName() + ":" + top.getLineNumber());
                }
                boolean infrastructure ="""))
        return copy

    def instrument(self, side, source, *, mutant):
        text = source.decode()
        if not mutant:
            if side == "parent":
                self.record["old"] = excerpt(text, [302])
            else:
                self.record["code"] = excerpt(text, [
                    221, 233, 234, 235, 236, 243, 263, 291, 299, 308, 309, 310,
                ])
        # Wrap the existing expressions in place so Java still short-circuits
        # them. Never call a condition that the unmodified build would skip.
        lines = text.splitlines(keepends=True)
        for n, name, expr in [
            (233, "optionPresent", "currentOption != null"),
            (233, "acceptsArg", "currentOption.acceptsArg()"),
            (233, "isArgument", "isArgument(token)"),
            (263, "isOption", "isOption(token)"),
            (263, "negative", "isNegativeNumber(token)"),
            (291, "isLongOption", "isLongOption(token)"),
            (291, "isShortOption", "isShortOption(token)"),
        ]:
            lines[n-1] = replace_once(lines[n-1], expr, f'cli37("{name}", {expr})')
        for n, name in [(235, "addValue"), (243, "parseOption")]:
            lines[n-1] = f'System.out.println("CLI37 branch {name}"); ' + lines[n-1]
        text = "".join(lines)
        pos = text.rindex("}")
        return (text[:pos] + """
    private static boolean cli37(String label, boolean value) {
        System.out.println("CLI37 " + label + " " + value);
        return value;
    }
""" + text[pos:]).encode()

    def observe(self, key, output):
        run = {}
        for line in output.splitlines():
            if line.startswith("CLI37 "):
                _, field, value = line.split()
                if field in run:
                    raise ValueError(f"Unexpected second {field} for the single-token fixture")
                run[field] = {"false": False, "true": True}.get(value, value)
        self.record["runs"][key] = run


if __name__ == "__main__":
    capture = Capture()
    result = run_cli37(Path(os.environ["JAVA_HOME"]) if "JAVA_HOME" in os.environ else None, capture=capture)
    if not result["matches_reference"]:
        raise ValueError("Instrumented builds disagree with the archived JUnit outcomes")
    capture.record.update({k: result[k] for k in ("test", "mutant", "observed")})
    path = Path(__file__).with_name("traces") / "cli37.json"
    path.write_text(json.dumps(capture.record, indent=2) + "\n")
    print(path)
