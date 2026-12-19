"""Small, fixed functional workloads, shared by the two revisions of each utility."""
import hashlib
import json
import os
import resource
import subprocess
import stat
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

TEXT = ["a:b::d\nx:y:z\nlast", "abc\ndef\n", "", "r\ts\tt\n1\t2\t3\n"]
ARGS = {
    "seq": [["1"], ["-2", "2"], ["01", "02", "11"], ["-w", "01", "1", "12"],
            ["-s", ",", "4"], ["0.1", ".2", "1"], ["-f", "%.2f", "3"], ["3", "-1", "-3"],
            ["1e1", "2", "16"], ["-w", "1.0", ".5", "3.0"]],
    "cut": [[*flag, mode, span] for flag, mode, span in product(
        [[], ["--complement"]], ["-c", "-b", "-f"], ["1", "2-", "1,3", "2-4,3-5"])]
        + [["-d", ":", "-f", "2-3"], ["-s", "-d", ":", "-f", "1", "--output-delimiter=+"]],
    "od": [[*fmt, *width] for fmt, width in product(
        [["-t", x] for x in ["c","x1","x2","u4","o2"]], [[], ["-w4"], ["-N","3"]])],
    "tail": [[mode, count] for mode, count in product(["-n","-c"], ["0","1","2","+2"])]
            + [["-q","a","b"], ["-v","a"]],
    "du": [["-b","a"], ["-sb","sub"], ["-ab","sub"], ["-x","sub"], ["-b","a","b"]],
    "ls": [["-1"], ["-A","sub"], ["-F","sub"], ["-d","sub"], ["-1","link","missing"],
           ["--color=always","-F","link"]],
    "expr": [["2","+","3"], ["7","-","12"], ["5","*","4"], ["8","/","3"],
             ["7",">","8"], ["x",":","x"], ["0","|","2"], ["012","=","12"]],
    "cp": [["a","new"], ["-i","a","b"], ["-n","a","b"], ["-R","sub","out"],
           ["--no-preserve=mode","a","new"], ["-p","a","new"]],
    "install": [["a","new"], ["-m","600","a","b"], ["-d","new"], ["-D","a","new/a"]],
    "mv": [["a","new"], ["-i","a","b"], ["-n","a","b"], ["sub","new"]],
    "rm": [["a"], ["-i","a"], ["--interactive=never","a"], ["-f","missing"], ["-r","sub"]],
}
PROGRAMS = {"1": ["rm","mv"], "10": ["cp","mv","install"]}


def programs(plan):
    return PROGRAMS.get(plan["case"], [Path(plan["diffs"][0]["file"]).stem])


def limits():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (256*1024, 256*1024))
    resource.setrlimit(resource.RLIMIT_AS, (256*1024**2, 256*1024**2))


def filesystem_state(base):
    result = {}
    pending = list(base.iterdir())
    while pending:
        path = pending.pop()
        info = path.lstat()
        mode = stat.S_IMODE(info.st_mode)
        name = str(path.relative_to(base))
        if stat.S_ISLNK(info.st_mode):
            result[name] = ["link",os.readlink(path)]
        elif stat.S_ISREG(info.st_mode):
            # A mutant can legitimately create an unreadable file. Capture its
            # mode first, then grant the observer access in this finished sandbox.
            if not mode & stat.S_IRUSR:
                path.chmod(mode | stat.S_IRUSR)
            result[name] = [mode & 0o777,hashlib.sha256(path.read_bytes()).hexdigest()]
        elif stat.S_ISDIR(info.st_mode):
            result[name] = ["directory",mode & 0o777]
            path.chmod(mode | 0o700)
            pending.extend(path.iterdir())
    return result


def observe(binaries, tests=None):
    reached = []
    results = {}
    for program, binary in binaries.items():
        inputs = TEXT if program in {"od","tail","cut"} else ["n\n", "y\n"] if program in {"cp","rm","mv"} else [""]
        for i, (argv, stdin) in enumerate(product(ARGS[program], inputs)):
            key = f"{program}/{i:03d} " + " ".join(argv)
            if tests is not None and key not in tests:
                continue
            with TemporaryDirectory() as tmp, TemporaryFile() as out, TemporaryFile() as err, TemporaryFile() as marker:
                base = Path(tmp)
                for name in ["a","b","sub/a"]:
                    path = base/name
                    path.parent.mkdir(exist_ok=True)
                    path.write_text(name+"\nbeta\ngamma\n")
                (base/"link").symlink_to("missing")
                try:
                    run = subprocess.run([program, *argv], executable=binary, input=stdin.encode(),
                                         stdout=out, stderr=err, cwd=base, timeout=1,
                                         preexec_fn=limits, pass_fds=(marker.fileno(),), env={"GDM_TRACE_FD":str(marker.fileno()), "LC_ALL":"C", "TZ":"UTC","PATH":"/usr/bin:/bin"})
                except subprocess.TimeoutExpired:
                    results[key] = None
                    continue
                if marker.tell():
                    reached.append(key)
                if run.returncode < 0:
                    results[key] = None
                    continue
                files = {}
                if program in {"cp","rm","mv","install"}:
                    files = filesystem_state(base)
                for file in (out, err):
                    file.seek(0)
                payload = [run.returncode, out.read().hex(), err.read().hex(), files]
                results[key] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return results, reached
