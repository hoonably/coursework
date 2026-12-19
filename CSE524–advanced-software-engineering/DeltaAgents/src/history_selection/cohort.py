"""Prepare paired source mutants using only the two pinned source trees."""
import hashlib
import json
import subprocess
import tarfile
from structure import context
from difflib import SequenceMatcher, unified_diff
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "datasets"
CACHE = ROOT / ".local/datasets/mutation-selection"
PROJECTS = ("coreutils-18", "commons-csv-16")
OPS = {"==": "!=", "!=": "==", "<": "<=", ">": ">=", "<=": "<", ">=": ">", "&&": "||", "||": "&&"}


def digest(value):
    return hashlib.sha256(value).hexdigest()


def save(file, data):
    file.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=file.parent, delete=False) as stream:
        json.dump(data, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    Path(stream.name).replace(file)


def load(file):
    return json.loads(file.read_bytes())


def git(repo, *args):
    return subprocess.check_output(["git", "--git-dir", str(repo), *args])


def repository(project):
    base = CACHE / project
    repo = base / "source.git"
    package = DATA / project
    info = load(package / "manifest.json")["source_archive"]
    archive = package / info["path"]
    if digest(archive.read_bytes()) != info["sha256"]:
        raise ValueError(f"Source archive checksum mismatch: {archive}")
    if not repo.is_dir():
        base.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=base) as tmp:
            with tarfile.open(archive) as tar:
                tar.extractall(tmp, filter="data")
            (Path(tmp) / "source.git").rename(repo)
    return repo


def cohort(project):
    rows = load(DATA / project / "manifest.json")["cases"]
    grouped = {}
    for r in rows:
        if project == "coreutils-18":
            pre, post = r["parent_of_introducing_commit"], r["introducing_commit"]
        else:
            pre, post = r["buggy_commit"], r["fixed_commit"]
        case = grouped.setdefault(post, dict(project=project, pre=pre, post=post,
                                              case=str(r["id"]), ids=[]))
        case["ids"].append(r["id"])
        if case["pre"] != pre:
            raise ValueError("Inconsistent parent revisions")
        if project == "coreutils-18":
            case["build_revision"] = r["benchmark_revision_after_introduction"]
    return list(grouped.values())


def parser_for(lang):
    from tree_sitter import Language, Parser
    if lang == "C":
        import tree_sitter_c as grammar
    else:
        import tree_sitter_java as grammar
    return Parser(Language(grammar.language()))


def walk(node):
    stack = [node]
    while stack:
        cur = stack.pop()
        yield cur
        stack.extend(reversed(cur.named_children))


def edits(parser, code):
    result = {}
    for fun in walk(parser.parse(code).root_node):
        if fun.type not in {"function_definition", "method_declaration", "constructor_declaration"}:
            continue
        name = fun.child_by_field_name("name")
        if name is None:
            decl = fun.child_by_field_name("declarator")
            while decl and decl.type != "identifier":
                decl = decl.child_by_field_name("declarator")
            name = decl
        if not name:
            continue
        function = name.text.decode()
        for expr in walk(fun):
            if expr.type != "binary_expression":
                continue
            operator = expr.child_by_field_name("operator")
            if not operator or operator.text.decode() not in OPS:
                continue
            line, col = operator.start_point
            result[(line, col)] = (function, operator.text.decode(), operator.start_byte, expr, fun)
    return result


def prepare(case, repo):
    pre, post = case["pre"], case["post"]
    lang = "C" if case["project"] == PROJECTS[0] else "Java"
    prefix, ext = ("src/", ".c") if lang == "C" else (case.get("java_source", "src/main/java")+"/", ".java")
    parser = parser_for(lang)
    rows, diffs = [], []
    paths = git(repo, "diff", "--no-renames", "--name-only", "--diff-filter=M", pre, post).decode().splitlines()
    for path in sorted(p for p in paths if p.startswith(prefix) and p.endswith(ext)):
        old, new = [git(repo, "show", f"{rev}:{path}") for rev in (pre, post)]
        before, after = old.split(b"\n"), new.split(b"\n")
        matching = SequenceMatcher(None, before, after, autojunk=False).get_opcodes()
        changes = [max(0, min(j, len(after)-1)) for tag, _, _, a, b in matching if tag != "equal"
                   for j in range(a, max(b, a+1))]
        if not changes:
            continue
        translation = {j+i-a: i for tag, a, b, j, _ in matching if tag == "equal" for i in range(a, b)}
        prior = edits(parser, old)
        lines = [v.decode(errors="replace") for v in after]
        delta = list(unified_diff([v.decode(errors="replace") for v in before], lines, n=2, lineterm=""))[2:]
        diffs.append({"file": path, "diff": "\n".join(delta)})
        for (line, col), (fn, op, byte, expr, fun) in edits(parser, new).items():
            oldsite = prior.get((translation.get(line), col))
            if not oldsite or oldsite[:2] != (fn, op):
                continue
            key = f"{post}/{path}/{line+1}/{col}/{op}"
            closest = min(changes, key=lambda i: abs(line-i))
            rows.append(dict(id=digest(key.encode())[:16], file=path, function=fn,
                             line=line+1, column=col, before_byte=oldsite[2], after_byte=byte,
                             original=op, replacement=OPS[op], distance=abs(line-closest),
                             before_expr=[oldsite[3].start_byte,oldsite[3].end_byte],
                             structure=context(expr,fun),
                             context="\n".join(lines[max(0,line-2):line+3]),
                             changed_context="\n".join(lines[max(0,closest-2):closest+3])))
    rows.sort(key=lambda r: r["id"])
    return {**case, "date": git(repo, "show", "-s", "--format=%ct", post).decode().strip(),
            "language": lang, "diffs": diffs, "eligible": len(rows), "candidates": rows}


def changed_source(code, row, side):
    offset = row["before_byte" if side == "pre" else "after_byte"]
    op = row["original"].encode()
    if code[offset:offset+len(op)] != op:
        raise ValueError(f"Mutation site mismatch {row['id']} {side}")
    replacement = row["replacement"].encode()
    mutated = code[:offset] + replacement + code[offset+len(op):]
    if side != "pre":
        return mutated
    start, end = row["before_expr"]
    end += len(replacement)-len(op)
    if row["file"].endswith(".java"):
        guard = b"gdm.Trace.hit()"
        return mutated[:start] + b"(" + guard + b" && (" + mutated[start:end] + b"))" + mutated[end:]
    prefix = b"static int gdm_trace_hit(void);\n"
    helper = b"""
#include <unistd.h>
#include <stdlib.h>
#include <errno.h>
static int gdm_trace_hit(void) {
    static int done;
    if (!done) {
        int saved = errno;
        const char *fd = getenv("GDM_TRACE_FD");
        if (fd) { (void) write(atoi(fd), "x", 1); }
        errno = saved;
        done = 1;
    }
    return 1;
}
"""
    return prefix + mutated[:start] + b"(gdm_trace_hit(), (" + mutated[start:end] + b"))" + mutated[end:] + helper
