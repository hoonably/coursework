"""Read source archives and apply a recorded paired mutation."""
import hashlib
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "data/datasets"
CACHE = ROOT / ".local/datasets/mutation-selection"
def digest(value):
    return hashlib.sha256(value).hexdigest()


def load(file):
    return json.loads(file.read_bytes())


def git(repo, *args):
    return subprocess.check_output(["git", "--git-dir", str(repo), *args])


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
