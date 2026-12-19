"""Download, instrument and execute the selected Commons IO revisions."""

from concurrent.futures import ThreadPoolExecutor
from base64 import b64decode
from dataclasses import dataclass, field, replace
from difflib import unified_diff
from hashlib import sha256
from pathlib import Path
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from urllib.request import urlopen


DATASET = Path(__file__).resolve().parent
PACKAGE = "org/apache/commons/io"
UPSTREAM = "https://raw.githubusercontent.com/apache/commons-io"
JUNIT = ("https://maven-central.storage-download.googleapis.com/maven2/org/junit/platform/"
         "junit-platform-console-standalone/1.11.4/junit-platform-console-standalone-1.11.4.jar")


@dataclass(frozen=True)
class Scenario:
    name: str
    target: str
    parent: str
    commit: str
    tests: tuple[str, ...]


SCENARIOS = (
    Scenario("reader", "ReaderInputStream", "1aa53cefbda51850ec04e11d6ae905aefe82b240",
             "c0eb48f7e83987c5ed112b82f0d651aff5149ae4",
             ("testReadZero", "testUTF8WithBufferedRead", "testUTF8WithSingleByteRead",
              "testUTF16WithSingleByteRead", "testReadZeroEmptyString")),
    Scenario("charsequence", "CharSequenceInputStream", "426cd8c52ef1732ad3a57171429bf7704d80bcc0",
             "24df623ed69f86a13a2ec453f480a4e3f93b04ff",
             ("testReadZero_EmptyString", "testBufferedRead_UTF8", "testSingleByteRead_UTF8",
              "testSingleByteRead_UTF16", "testMarkSupported", "testMarkReset_UTF8")),
)

EXTENDED_REVISIONS = {
    "reader": ("fe0db49d62f50afabf12da2b9077ed87c0f37ed1",
               "effe551657921069b871519156a934e4ef3ae916",
               "16a7be9334f986fad9c0a4ede14f5d4ac6d567fc"),
    "charsequence": ("a1f4d43253ac11abe8cf3ed53876dabc885d7b30",
                     "cbc5a146154ada255d491d6509497d0d57bad336",
                     "7c58d8a9919c5c9dbc1485a21d56bb3f37444060"),
}


FOLLOWUP_REVISIONS = {
    "reader": ("0986e7970561a77ade9bdaaf701e14017d105464",
               "c898e483939740e706157b63b32cbe6f08a931a5",
               "53c170c4923d2fffc3f536189ab6b3f43149f8d3",
               "269edfd2ed6fbb86ef81b77dd5fafcab7583209d",
               "a5356b490105061d1cca7c153f2881a89a963cc0"),
    "charsequence": ("586d223e8049873dfa350e5f575e3c03e714dbcf",
                     "290ced5f70db2d51fb282f49a1f7f0d8e272cae3",
                     "8db20da2ea53b8598e92fc0672482a74acb06845",
                     "401d17349e7ec52d8fa866c35efd24103f332c29",
                     "cb895379b92e9c3b0a1f745dc83c2f725acf30d7"),
}


def revision_ids(scenario, total_commits, revision_set="original"):
    if revision_set == "followup":
        return FOLLOWUP_REVISIONS[scenario.name]
    existing = (scenario.parent, scenario.commit)
    return EXTENDED_REVISIONS[scenario.name] + existing if total_commits == 10 else existing


@dataclass(frozen=True)
class Mutant:
    slot: int
    node: str
    operator: str
    original: str
    replacement: str
    method: str
    site: int = 0
    operation: str = "SET"
    operand: int = 0

    @property
    def identity(self):
        # The node is a unique return statement in the named method. Operators
        # act on its return expression at relative position zero.
        return self.method, self.node, self.operator, 0, self.original, self.replacement


@dataclass
class Revision:
    scenario: Scenario
    commit: str
    target: str
    test_source: str
    dependency: str
    mutants: tuple[Mutant, ...]
    classes: Path
    junit: Path
    java: str
    tests: dict[str, str]
    methods: dict[str, str]
    coverage: dict = field(default_factory=dict)
    diff: str = ""


@dataclass
class Execution:
    result: str | None
    seconds: float
    visits: list[int] = field(default_factory=list)
    infections: list[int] = field(default_factory=list)
    entered_single: int = 0
    details: str = ""


class Deadline:
    def __init__(self, seconds):
        self.restart(seconds)

    def restart(self, seconds):
        self.end = time.monotonic() + seconds

    def timeout(self, cap):
        remaining = self.end - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Pilot time budget exhausted")
        return min(cap, remaining)


def fetch(url, path, deadline):
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=deadline.timeout(15)) as response:
            payload = response.read()
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            stream.write(payload)
        Path(stream.name).replace(path)
    return path


def find_jdk(jdk):
    home = jdk or os.environ.get("JAVA_HOME")
    if home:
        suffix = ".exe" if os.name == "nt" else ""
        tools = tuple(str(Path(home).resolve() / "bin" / (name + suffix)) for name in ("java", "javac"))
        if all(Path(tool).is_file() for tool in tools):
            return tools
        raise ValueError("The JDK directory must contain bin/java and bin/javac")
    java, javac = shutil.which("java"), shutil.which("javac")
    if not java or not javac:
        raise ValueError("JDK 17+ is required. Set JAVA_HOME or pass --jdk")
    return java, javac


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected one instrumentation site for {old!r}")
    return source.replace(old, new, 1)


def instrument(source, scenario, mutant_count=100):
    reader = scenario.name == "reader"
    buffer = "encoderOut" if reader else "this.bbuf"
    end_of_stream = "EOF" if "import static org.apache.commons.io.IOUtils.EOF;" in source else ("-1" if reader else "EOS")
    count = f"read == 0 && endOfInput ? {end_of_stream} : read" if reader else (
        f"bytesRead == 0 && !this.cbuf.hasRemaining() ? {end_of_stream} : bytesRead"
    )
    signature = "public int read() throws IOException {"
    mask = f"{buffer}.get() & 0xFF"
    mutations = [
        Mutant(0, "buffered-byte", "REMOVE_MASK", mask, f"{buffer}.get()", "read()", 0, "RAW", 0),
        Mutant(1, "buffered-byte", "NARROW_MASK", mask, f"{buffer}.get() & 0x7F", "read()", 0, "AND", 127),
        Mutant(2, "zero-length", "REPLACE_CONSTANT", "0", "1", "read(byte[],int,int)", 1, "SET", 1),
        Mutant(3, "bulk-count", "DECREMENT_POSITIVE_COUNT", count,
               "max(1, original - 1) when original > 1", "read(byte[],int,int)", 2, "SUB", 1),
    ]
    patched = replace_once(source, signature, signature + "\n        Probe.singleRead();")
    patched = replace_once(patched, f"return {mask};", f"return Probe.mask({buffer}.get());")
    patched = replace_once(patched, "return 0;", "return Probe.value(1, 0);")
    patched = replace_once(patched, f"return {count};", f"return Probe.value(2, {count});")
    if not reader:
        original = "this.bbuf.remaining() + this.cbuf.remaining()"
        mutations.append(Mutant(4, "available", "REPLACE_EXPRESSION", original, "0", "available()", 3, "SET", 0))
        mutations.append(Mutant(5, "mark-supported", "NEGATE_BOOLEAN", "true", "false", "markSupported()", 4, "SET", 0))
        patched = replace_once(patched, f"return {original};", f"return Probe.value(3, {original});")
        patched = replace_once(patched, "return true;", "return Probe.value(4, 1) != 0;")
    for operand in range(1, 33):
        mutations.append(Mutant(len(mutations), "buffered-byte", "XOR", mask, f"original ^ {operand}",
                                "read()", 0, "XOR", operand))
    for operand in range(231, 255):
        mutations.append(Mutant(len(mutations), "buffered-byte", "NARROW_MASK", mask, f"original & 0x{operand:X}",
                                "read()", 0, "AND", operand))
    for operand in range(2, 22):
        mutations.append(Mutant(len(mutations), "zero-length", "REPLACE_CONSTANT", "0", str(operand),
                                "read(byte[],int,int)", 1, "SET", operand))
    for operand in range(2, 2 + 100 - len(mutations)):
        mutations.append(Mutant(len(mutations), "bulk-count", "DECREMENT_POSITIVE_COUNT", count,
                                f"max(1, original - {operand}) when original > 1",
                                "read(byte[],int,int)", 2, "SUB", operand))
    if mutant_count > 100:
        for operand in range(33, 79):
            mutations.append(Mutant(len(mutations), "buffered-byte", "XOR", mask, f"original ^ {operand}",
                                    "read()", 0, "XOR", operand))
        for operand in range(160, 200):
            mutations.append(Mutant(len(mutations), "buffered-byte", "NARROW_MASK", mask, f"original & 0x{operand:X}",
                                    "read()", 0, "AND", operand))
        for operand in range(0, 256, 4):
            mutations.append(Mutant(len(mutations), "buffered-byte", "PERTURB_BYTE_VALUE", mask,
                                    f"original == {operand} ? original ^ 1 : original", "read()", 0, "AT_VALUE", operand))
    if mutant_count > 250:
        for operand in range(79, 256):
            mutations.append(Mutant(len(mutations), "buffered-byte", "XOR", mask, f"original ^ {operand}",
                                    "read()", 0, "XOR", operand))
        for operand in range(1, 74):
            mutations.append(Mutant(len(mutations), "buffered-byte", "NARROW_MASK", mask, f"original & 0x{operand:X}",
                                    "read()", 0, "AND", operand))
    if mutant_count > len(mutations):
        raise ValueError(f"Requested {mutant_count} mutants but only {len(mutations)} are available")
    if mutant_count < len(mutations):
        groups = {}
        for mutant in mutations:
            groups.setdefault((mutant.site, mutant.operation), []).append(mutant)
        sampled = [group[index] for index in range(max(map(len, groups.values())))
                   for group in groups.values() if index < len(group)][:mutant_count]
        mutations = [replace(mutant, slot=slot) for slot, mutant in enumerate(sampled)]
    return patched, tuple(mutations)


def java_variants(mutants):
    specs = ",\n".join(f"        {{{mutant.site}, Probe.{mutant.operation}, {mutant.operand}}}" for mutant in mutants)
    return ("package org.apache.commons.io.input;\n"
            "final class ProbeVariants {\n"
            f"    static final int[][] SPECS = {{\n{specs}\n    }};\n"
            "}\n")


def method_text(source, declaration):
    # The pilot's top-level Java methods close on their own four-space line.
    match = re.search(r"^    (?:public|private|protected) [^\n]*" + declaration +
                      r"[^\n]*\{\n.*?^    }", source, re.M | re.S)
    if not match:
        raise ValueError(f"Cannot locate Java method {declaration}")
    return match.group()


def execute_batch(revision, pairs, deadline):
    cap = 12 if len(pairs) > 1 or pairs[0][1] is None else 4
    allowed = deadline.timeout(cap)
    cmd = [revision.java, "-Xmx96m"]
    cmd += ["-cp", os.pathsep.join(map(str, (revision.classes, revision.junit))),
            "org.apache.commons.io.input.Probe",
            f"org.apache.commons.io.input.{revision.scenario.target}Test",
            *(f"{mutant.slot if mutant is not None else -1}:{test}" for test, mutant in pairs)]
    try:
        process = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", timeout=allowed)
        output = process.stdout
        failure = (process.stderr or "Java test produced no result")[-1500:]
    except subprocess.TimeoutExpired as error:
        if allowed < cap:
            raise TimeoutError("Pilot time budget exhausted during Java execution") from None
        output = (error.stdout or b"").decode("utf-8", errors="replace")
        failure = "test batch timeout"
    results = {}
    pattern = r"^AIREMT (\d+) ([KN]) ([\d.]+) (\d+) (\[.*?\]) (\[.*?\]) ([A-Za-z0-9+/=]+)$"
    for index, result, seconds, entered, visits, infections, details in re.findall(pattern, output, re.M):
        results[int(index)] = Execution(result, float(seconds), json.loads(visits), json.loads(infections),
                                        int(entered), b64decode(details).decode("utf-8") if result == "K" else "")
    # Recover missing independent results on their own JVMs after a batch failure.
    missing = Execution(None, cap, details=failure)
    return [results[index] if index in results else
            (execute_batch(revision, [pair], deadline)[0] if len(pairs) > 1 else missing)
            for index, pair in enumerate(pairs)]


def execute(revision, test, deadline, mutant=None):
    return execute_batch(revision, [(test, mutant)], deadline)[0]


def prepare(scenario, commit, cache, junit, jdk, deadline, workers, mutant_count=100):
    base = cache / commit
    files = [f"main/java/{PACKAGE}/input/{scenario.target}.java",
             f"test/java/{PACKAGE}/input/{scenario.target}Test.java",
             f"main/java/{PACKAGE}/IOUtils.java"]
    if scenario.name == "charsequence":
        files.append(f"main/java/{PACKAGE}/Charsets.java")

    def get(name):
        return fetch(f"{UPSTREAM}/{commit}/src/{name}", base / "upstream" / name, deadline).read_text(encoding="utf-8")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        target, test_source, io_utils, *charsets = pool.map(get, files)
    dependency = ""
    if "import static org.apache.commons.io.IOUtils.EOF;" in target:
        eof, = re.findall(r"public static final int EOF\s*=\s*(-?\d+);", io_utils)
        dependency = f"package org.apache.commons.io; public final class IOUtils {{ public static final int EOF = {eof}; }}\n"
    instrumented, mutants = instrument(target, scenario, mutant_count)
    sources = {
        f"{scenario.target}.java": instrumented,
        f"{scenario.target}Test.java": test_source.replace("new Random()", "new Random(42L)"),
        "Probe.java": (DATASET / "Probe.java").read_text(encoding="utf-8"),
        "ProbeVariants.java": java_variants(mutants),
    }
    if dependency:
        sources["IOUtils.java"] = dependency
    if charsets:
        sources["Charsets.java"] = charsets[0]
    build_id = sha256(json.dumps([jdk, sources], sort_keys=True).encode()).hexdigest()[:16]
    build = base / build_id
    classes = build / "classes"
    if not (build / "ready").is_file():
        classes.mkdir(parents=True, exist_ok=True)
        paths = []
        for filename, source in sources.items():
            path = build / filename
            path.write_text(source, encoding="utf-8")
            paths.append(str(path))
        subprocess.run([jdk[1], "-encoding", "UTF-8", "-cp", str(junit), "-d", str(classes), *paths],
                       check=True, timeout=deadline.timeout(25))
        (build / "ready").touch()

    tests = {name: method_text(sources[f"{scenario.target}Test.java"], re.escape(name) + r"\(")
             for name in scenario.tests}
    methods = {name: method_text(target, pattern) for name, pattern in [
        ("read()", r"\bread\(\)"),
        ("read(byte[],int,int)", r"\bread\((?:final )?byte\[\] \w+, (?:final )?int \w+, (?:final )?int \w+\)"),
        ("fillBuffer", r"\bfillBuffer\(\)"),
    ]}
    if charsets:
        for name in ("available", "markSupported"):
            methods[name + "()"] = method_text(target, rf"\b{name}\(\)")
    revision = Revision(scenario, commit, target, sources[f"{scenario.target}Test.java"],
                        dependency + "".join(charsets), mutants, classes, junit, jdk[0], tests, methods)
    revision.coverage = dict(zip(tests, execute_batch(revision, [(test, None) for test in tests], deadline)))
    failed = {test: result.details for test, result in revision.coverage.items() if result.result != "N"}
    if failed:
        raise ValueError(f"Original tests failed for {commit}: {failed}")
    return revision


def set_diff(old, current):
    filename = f"{current.scenario.target}.java"
    current.diff = "".join(unified_diff(old.target.splitlines(True), current.target.splitlines(True),
                                       fromfile=f"{old.commit}/{filename}", tofile=f"{current.commit}/{filename}"))
