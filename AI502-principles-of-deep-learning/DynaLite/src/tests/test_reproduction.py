"""CPU regression tests for staging, dispatch, scoring, resume and paper assets."""

import gzip
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
sys.path[:0] = [str(EXP / "common"), str(EXP / "robocasa/planner")]
from calibration import calibration_pool, slots
from design import NATIVE, choices, plans, total
from protocol import cal_cases, round_cases, single_plans
from select_single import cached, winners

PAPER = ROOT / "results/paper/robocasa"


def fake_worker(stack, slot, directory):
    stack.callback((directory / f"closed-{slot}").touch)

    def handle(idx):
        time.sleep(0.09 if idx == 0 else 0.015)
        with (directory / f"{idx}.json").open("x") as f:
            json.dump([slot, os.getpid()], f)

    return handle


class QueueTests(unittest.TestCase):
    def test_three_slots_and_join(self):
        from contextlib import ExitStack

        with (
            tempfile.TemporaryDirectory() as tmp,
            ExitStack() as stack,
            patch.dict(os.environ, PAPER_SEARCH_SLOTS="3"),
        ):
            root = Path(tmp)
            primary = fake_worker(stack, 0, root)
            with calibration_pool(primary, fake_worker, root) as dispatch:
                dispatch(range(12))
                dispatch([])
                dispatch(range(12, 20))
            jobs = [json.loads((root / f"{i}.json").read_text()) for i in range(20)]
            self.assertEqual({slot for slot, _ in jobs}, {0, 1, 2})
            self.assertEqual(len({pid for _, pid in jobs}), 3)
            self.assertTrue(all((root / f"closed-{s}").exists() for s in [1, 2]))
            self.assertFalse((root / "closed-0").exists())

    def test_serial(self):
        seen = []
        with (
            patch.dict(os.environ, PAPER_SEARCH_SLOTS="1"),
            calibration_pool(seen.append, None) as dispatch,
        ):
            dispatch([3, 1, 2])
        self.assertEqual(seen, [3, 1, 2])
        with patch.dict(os.environ, PAPER_SEARCH_SLOTS="4"), self.assertRaises(ValueError):
            slots()

    def test_error_does_not_release_timing(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, PAPER_SEARCH_SLOTS="2"):

            def fail(_):
                raise RuntimeError("planner failure")

            with self.assertRaisesRegex(RuntimeError, "planner failure"):
                with calibration_pool(fail, fake_worker, Path(tmp)) as dispatch:
                    dispatch(range(4))
            self.assertTrue((Path(tmp) / "closed-1").exists())


class ExperimentTests(unittest.TestCase):
    def test_masks_and_shared_scores(self):
        self.assertEqual(len(choices(NATIVE["action"][0])), 16)
        self.assertEqual(len(list(plans("future"))), 64)
        self.assertEqual(np.prod([len(choices(m)) for m in NATIVE["value"]]), 512**3)
        rows = json.loads(gzip.decompress((PAPER / "calibration.json.gz").read_bytes()))
        chosen = json.loads((PAPER / "selection.json").read_text())
        singles = single_plans(chosen["single_stages"])
        self.assertEqual([total(p) for p in singles.values()], [224, 212, 200, 124])
        self.assertEqual([r["index"] for r in rows], list(range(20)))
        for stage in ("future", "value"):
            scores, idx = winners(
                np.asarray([cached(r, stage, NATIVE[stage]) for r in rows], dtype=np.float32)
            )
            np.testing.assert_allclose(scores, [r["official_scores"] for r in rows], atol=1e-6, rtol=0)
            np.testing.assert_array_equal(idx, [r["official_winner"] for r in rows])

    def test_held_out_tasks(self):
        cal = cal_cases()
        episodes = [x for k in range(10) for x in round_cases(k)]
        self.assertEqual(len(set(cal)), 20)
        self.assertEqual(len(set(episodes)), 150)
        self.assertTrue({a[0] for a in cal}.isdisjoint(a[0] for a in episodes))

    def test_stage_and_prevent_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "replay"
            command = [sys.executable, EXP / "stage.py", folder]
            subprocess.run(command, check=True, capture_output=True)
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
            for path in [
                "common/calibration.py",
                "robocasa/pipeline.py",
                "robocasa/search_value.cpp",
                "aloha-action/reference.json",
                "aloha-single/run.py",
                "diagnostics/swap.py",
                "run.sh",
            ]:
                self.assertTrue((folder / path).is_file(), path)
            subprocess.run(["bash", "-n", folder / "run.sh"], check=True)

    def test_no_unused_graphics(self):
        report = ROOT / "report/final"
        seen = set()

        def collect(path):
            self.assertNotIn(path, seen)
            seen.add(path)
            text = (report / path).read_text()
            for name in re.findall(r"\\input\{(sections/[^}]+)\}", text):
                collect(name + ".tex")

        collect("final.tex")
        self.assertEqual(
            {str(f.relative_to(report)) for f in (report / "sections").glob("*.tex")},
            seen - {"final.tex"},
        )
        body = "\n".join((report / name).read_text() for name in seen)
        figures = re.findall(r"\\includegraphics(?:\[[^]]+\])?\{([^}]+)\}", body)
        self.assertEqual(set(figures), {p.stem for p in (report / "figure/plots").glob("*.pdf")})



class FinalReport(unittest.TestCase):
    def test_matched_evaluation(self):
        figure = ROOT / "report/final/figure"
        data = json.loads((figure / "data/robocasa_evaluation.json").read_text())
        self.assertEqual(data["trials"], 500)
        self.assertEqual(data["mixed_source"], "joint-search")
        self.assertEqual(len(data["modes"]), 8)
        for mode in data["modes"].values():
            self.assertEqual(len(mode["gaps_mm"]), 500)
            self.assertEqual(len(mode["by_task"]), 10)
            self.assertEqual(sum(t["successes"] for t in mode["by_task"].values()), mode["successes"])
            self.assertEqual(mode["successes"], 306 + mode["gain"] - mode["loss"])

    def test_readme_reproduces_table(self):
        output = subprocess.check_output(
            [sys.executable, ROOT / "analysis/verify.py"], text=True
        )
        self.assertIn(output.strip(), (ROOT.parent / "README.md").read_text())

    def test_relative_links(self):
        for path in ROOT.parent.rglob("*.md"):
            if any(part.startswith(".") for part in path.relative_to(ROOT.parent).parts):
                continue
            for link in re.findall(r"\]\(([^)]+)\)", path.read_text()):
                if "://" not in link:
                    self.assertTrue((path.parent / link.split("#")[0]).exists(), (path, link))


if __name__ == "__main__":
    unittest.main()
