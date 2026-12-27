"""Use CoREBenchx's configured GNU build for a revision, in a private work copy."""
import os
from time import monotonic
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from cli_cases import observe, programs
from cohort import CACHE, changed_source, git


class CoreSuite:
    def __init__(self, plan, repo, side, work):
        self.side = side
        self.repo = repo
        self.plan = plan
        self.root = Path(os.environ.get("COREBENCH_ROOTFS", CACHE/"corebench-env/rootfs")).resolve()
        template = self.root/"root/corerepo/coreutils"/plan["build_revision"][:8]/"coreutils"
        if not (template/"Makefile").is_file():
            raise FileNotFoundError(f"Missing configured CoREBenchx tree: {template}")
        # chroot resolves project-local copies through its own /tmp.
        self.temp = TemporaryDirectory(prefix="history-", dir=self.root/"tmp")
        self.tree = Path(self.temp.name)/"coreutils"
        self.progs = programs(plan)
        try:
            self._copy_and_build(template)
        except BaseException:
            self.close()
            raise

    def close(self):
        self.temp.cleanup()

    def _copy_and_build(self, template):
        shutil.copytree(template, self.tree, symlinks=True,
                        ignore=shutil.ignore_patterns(".git", "._bootmp"))
        # Start from one configured build for both revisions. Restore every changed
        # production source/header from the pinned revision, including shared helpers.
        changed = git(self.repo, "diff", "--no-renames", "--name-only",
                      self.plan["pre"], self.plan["post"]).decode().splitlines()
        self.sources = {}
        for name in changed:
            if not name.startswith(("src/", "lib/")) or not name.endswith((".h", ".c")):
                continue
            file = self.tree/name
            ref = self.plan[self.side] + ":" + name
            if not git(self.repo, "ls-tree", self.plan[self.side], "--", name).strip():
                file.unlink(missing_ok=True)
                continue
            code = git(self.repo, "show", ref)
            file.write_bytes(code)
            self.sources[name] = code
        self.recursive = (self.tree/"src/Makefile").exists()
        self.target = {p:"ginstall" if p=="install" else p for p in self.progs}
        self.build()
        self.binaries = {name: self.tree/"src"/self.target[name] for name in self.progs}
        if not all(path.is_file() for path in self.binaries.values()):
            raise RuntimeError("Missing historical binary after building")

    def build(self):
        build = self.tree/"src" if self.recursive else self.tree
        targets = [("" if self.recursive else "src/")+target for target in self.target.values()]
        inside = "/" + str(build.relative_to(self.root))
        cmd = ["unshare", "-Ur", "chroot", self.root, "/usr/bin/env", "-i",
               "PATH=/usr/local/bin:/usr/bin:/bin", "LC_ALL=C", "HOME=/tmp",
               "make", "-C", inside, "-o", "Makefile", "-o", "config.status", "-j2", *targets]
        run = subprocess.run(cmd, capture_output=True, timeout=120)
        if run.returncode:
            raise RuntimeError((run.stdout + run.stderr).decode(errors="replace")[-2600:])

    def observe(self, row=None, tests=None):
        if row is None:
            outcomes, self.reached = observe(self.binaries, tests)
            return outcomes
        file = self.tree/row["file"]
        code = self.sources[row["file"]]
        file.write_bytes(changed_source(code, row, self.side))
        try:
            started = monotonic()
            self.build()
            self.build_seconds = monotonic()-started
            started = monotonic()
            outcomes, self.reached = observe(self.binaries, tests)
            self.test_seconds = monotonic()-started
            return outcomes
        finally:
            file.write_bytes(code)
