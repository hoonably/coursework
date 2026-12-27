"""Run identical parent JUnit test bytecode against both Commons CSV revisions."""
import io
import os
from time import monotonic
import shutil
import subprocess
import tarfile
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from tempfile import TemporaryDirectory

from cohort import DATA, HERE, changed_source, git


def export(repo, revision, path, destination):
    archive = git(repo, "archive", revision, path)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(destination, filter="data")


class JavaSuite:
    def __init__(self, plan, repo, side, work):
        self.work = work
        self.extra_java_options = []
        if plan.get("project") == "commons-cli-expansion":
            self.extra_java_options = ["-Dgdm.projectPackage=org.apache.commons.cli.", "-Dgdm.junit3=true"]
        self.repo = repo
        self.side = side
        self.revision = plan[side]
        java_home = os.environ.get("JAVA_HOME")
        self.java = str(Path(java_home)/"bin/java") if java_home else "java"
        self.javac = str(Path(java_home)/"bin/javac") if java_home else "javac"
        parent = work / "parent"
        source = work / "subject"
        export(repo, plan["pre"], "src", parent)
        source_path = plan.get("java_source", "src/main/java")
        export(repo, self.revision, source_path, source)
        self.source = source
        self.classes = work / "classes"
        self.tests = work / "tests"
        parent_classes = work / "parent-classes"
        build_files = set(git(repo, "ls-tree", "--name-only", plan["pre"]).decode().splitlines())
        descriptor = "project.xml" if "pom.xml" not in build_files and "project.xml" in build_files else "pom.xml"
        legacy = os.environ.get("GDM_JAVA_LEGACY_JARS") if descriptor == "project.xml" else None
        self.jars = self.dependencies(git(repo, "show", f"{plan['pre']}:{descriptor}"), legacy=legacy)
        for dest, tree in [(parent_classes, parent), (self.classes, source)]:
            self.compile(sorted((tree/source_path).rglob("*.java")), dest, self.jars)
        test_root = parent / plan.get("java_tests", "src/test/java")
        self.names = []
        self.exclusions = {}
        for test in sorted(test_root.rglob("*Test.java")):
            if "performance" in test.stem.lower() or "benchmark" in test.stem.lower():
                continue
            name = ".".join(test.relative_to(test_root).with_suffix("").parts)
            try:
                self.compile([test], self.tests, [parent_classes, self.tests, *self.jars], test_root)
            except subprocess.CalledProcessError as exc:
                self.exclusions[name] = exc.stderr.decode(errors="replace")[-1200:]
            else:
                self.names.append(name)
        self.compile([HERE/"MethodSuite.java",HERE/"Trace.java"], self.tests, self.jars)
        if not self.names:
            raise ValueError(f"No parent JUnit test class compiled: {self.exclusions}")
        self.resources = parent / "src/test/resources"

    @staticmethod
    def dependencies(pom, *, legacy=None):
        jars = DATA / "commons-csv-16/benchmark/Csv/lib"
        # Put the chosen JUnit and Hamcrest first. Resolve each other artifact to one version.
        chosen = {}
        for jar in sorted(jars.rglob("*.jar"), key=lambda p: tuple(map(int,re.findall(r"\d+",p.parent.name)))):
            chosen[jar.parent.parent] = jar
        for dep in ET.fromstring(pom).findall(".//{*}dependency"):
            group, name, ver = (dep.findtext("{*}"+field,"") for field in ("groupId","artifactId","version"))
            artifact = jars / group.replace(".","/") / name
            matches = list((artifact/ver).glob("*.jar"))
            if legacy and not matches:
                matches = list((Path(legacy)/group.replace(".","/")/name/ver).glob("*.jar"))
            if len(matches)==1:
                chosen[artifact] = matches[0]
        return [next(jars.glob("junit/junit/4.12/*.jar")),
                next(jars.glob("org/hamcrest/hamcrest-core/1.3/*.jar")),
                *[j for j in chosen.values() if "junit" not in j.parts and "hamcrest-core" not in j.parts]]

    def compile(self, files, dest, dependencies, sourcepath=None):
        dest.mkdir(exist_ok=True)
        cmd = [self.javac, "-J-XX:ActiveProcessorCount=1", "-encoding", "UTF-8", "-proc:none",
               "-cp", os.pathsep.join(map(str, dependencies)), "-d", dest]
        if sourcepath:
            cmd.extend(["-sourcepath", sourcepath])
        subprocess.run([*cmd, *files], check=True, capture_output=True, timeout=90)

    def observe(self, row=None, tests=None):
        self.reached = []
        started = monotonic()
        with TemporaryDirectory(dir=self.work) as temp:
            folder = Path(temp)
            deps = [self.classes, self.tests, self.resources, *self.jars]
            if row:
                file = folder / Path(row["file"]).name
                original = (self.source / row["file"]).read_bytes()
                file.write_bytes(changed_source(original, row, self.side))
                mutant = folder / "classes"
                self.compile([file], mutant, [self.classes, self.tests, *self.jars])
                deps.insert(0, mutant)
            self.build_seconds = monotonic()-started
            started = monotonic()
            if self.resources.exists():
                local = folder / "src/test/resources"
                local.parent.mkdir(parents=True)
                # Tests can create files. Each JVM gets a private resources directory.
                shutil.copytree(self.resources, local, copy_function=shutil.copyfile)
                deps[deps.index(self.resources)] = local
            test_options = []
            if tests is not None:
                subset = folder/"test-ids"
                subset.write_text("\n".join(sorted(tests)))
                test_options = ["-Dgdm.tests="+str(subset)]
            cmd = [self.java, "--add-opens=java.base/java.lang=ALL-UNNAMED", *self.extra_java_options, *test_options, "-XX:ActiveProcessorCount=1", "-Xmx192m", "-Dfile.encoding=UTF-8",
                   "-Duser.language=en", "-Duser.country=US", "-Duser.timezone=UTC",
                   "-cp", os.pathsep.join(map(str, deps)), "MethodSuite", *self.names]
            try:
                run = subprocess.run(cmd, cwd=folder, capture_output=True, timeout=35)
                data = run.stdout
                if run.returncode and not data:
                    raise RuntimeError(run.stderr.decode(errors="replace")[-1200:])
            except subprocess.TimeoutExpired as exc:
                data = exc.stdout or b""
            results = {}
            for line in data.decode(errors="replace").splitlines():
                fields = line.split("\t")
                if len(fields) == 2 and fields[0] == "GDM-TEST":
                    results[fields[1]] = None
                if len(fields) == 4 and fields[0] == "GDM-OUT" and fields[2] in ("PASS", "FAIL"):
                    results[fields[1]] = fields[2]
                    if fields[3]=="true":
                        self.reached.append(fields[1])
            self.test_seconds = monotonic()-started
            return results
