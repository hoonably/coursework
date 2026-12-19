"""DistilBERT decision inputs and subprocess inference client."""

import json
import math
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from threading import Thread


ACTIONS = ("EXECUTE", "PREDICT", "REUSE")
OPERATORS = ("REPLACE_CONSTANT", "DECREMENT_POSITIVE_COUNT", "NEGATE_BOOLEAN", "REPLACE_EXPRESSION",
             "REMOVE_MASK", "NARROW_MASK", "XOR")
FEATURE_VERSION = 1


def features(case, operator):
    reach, infection = case["reach"], case["infect"]
    execute_ms = max(case["ms"], 1)
    predict_ms = max(case["prediction_ms"], 1)
    accuracy = case.get("prediction_accuracy")
    return [*[float(action in case["allowed"]) for action in ACTIONS],
            math.log1p(reach) / 10, math.log1p(infection) / 10, infection / max(1, reach),
            float(case["prior"] == "K"), float(case["prior"] == "N"),
            math.log1p(execute_ms) / 10, math.log1p(predict_ms) / 10,
            max(-1, min(1, math.log(execute_ms / predict_ms) / 5)),
            math.log1p(case.get("prediction_validation_n", 0)) / 10,
            0.0 if accuracy is None else accuracy, float(accuracy is not None),
            *[float(operator == item) for item in OPERATORS]]


def case_text(row):
    case, mutant = row["evidence"], row["mutant"]
    return (f"Mutation {row['operator']} in {mutant[0]}: {mutant[4]} becomes {mutant[5]}. "
            f"JUnit {row['test']}; history {case['prior']}; hits {case['reach']}; infections {case['infect']}. "
            f"Actions {', '.join(case['allowed'])}; run {case['ms']} ms; predict {case['prediction_ms']} ms; "
            f"prior prediction audit {case['prediction_validation_n']} cases at {case['prediction_accuracy']}.")


class DecisionStudent:
    def __init__(self, checkpoint, base, python, distro, project, log_path):
        self.checkpoint = Path(checkpoint).resolve()
        self.base = base
        self.python = python or sys.executable
        self.distro = distro
        self.project = project
        self.log_path = log_path
        self.process = None
        self.output = Queue()
        if not self.checkpoint.is_file():
            raise ValueError(f"Decision checkpoint does not exist: {self.checkpoint}")
        if distro and not python:
            raise ValueError("Supply --student-python to use the DistilBERT student in WSL")

    def wsl_path(self, path):
        return subprocess.check_output(["wsl.exe", "-d", self.distro, "--exec", "wslpath", "-a", path.as_posix()],
                                       encoding="utf-8", timeout=10).strip()

    def start(self):
        checkpoint = self.wsl_path(self.checkpoint) if self.distro else str(self.checkpoint)
        command = [self.python, "-B", "-u", "-m", "training.student_worker", "--checkpoint", checkpoint]
        if self.base:
            command += ["--base", self.base]
        if self.distro:
            command = ["wsl.exe", "-d", self.distro, "--cd", self.wsl_path(self.project), "--exec", *command]
        with self.log_path.open("w", encoding="utf-8") as log:
            self.process = subprocess.Popen(command, cwd=self.project, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=log, text=True, encoding="utf-8")
        Thread(target=self.read, daemon=True).start()
        if self.receive(90) != {"ready": True}:
            raise ValueError(f"DistilBERT worker failed to start. See {self.log_path}")

    def read(self):
        for line in self.process.stdout:
            self.output.put(line)
        self.output.put(None)

    def receive(self, timeout):
        try:
            line = self.output.get(timeout=timeout)
        except Empty:
            raise TimeoutError(f"DistilBERT worker timed out. See {self.log_path}") from None
        if line is None:
            raise ValueError(f"DistilBERT worker stopped. See {self.log_path}")
        return json.loads(line)

    def predict_many(self, cases):
        if not cases:
            return []
        self.process.stdin.write(json.dumps(cases) + "\n")
        self.process.stdin.flush()
        actions = self.receive(35)["actions"]
        if len(actions) != len(cases):
            raise ValueError("DistilBERT returned an incorrect number of decisions")
        return actions

    def close(self):
        if self.process is None:
            return
        self.process.stdin.close()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=5)
        self.process.stdout.close()
