"""Pair post-TCE MART mutants at unchanged source anchors across a commit."""

import argparse
import csv
import difflib
import json
import math
import random
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from .label import OURS, local


def source_lines(source):
    return local(source).read_text(encoding="utf-8").splitlines()


def metadata(directory):
    data = json.loads((directory / "mutantsInfos.json").read_text(encoding="utf-8"))
    return {int(mutant_id): row for mutant_id, row in data.items()}


def location(row, program):
    match = re.search(r"(?:^|[/\\])" + re.escape(program) + r"\.c:(\d+):(\d+)$", row["SrcLoc"])
    return tuple(map(int, match.groups())) if match else None


def groups(items, program, align=None):
    result = defaultdict(list)
    for mutant_id, row in items.items():
        point = location(row, program)
        if point is None:
            continue
        line, column = point
        aligned = line if align is None else align.get(line)
        if aligned:
            result[(aligned, column, row["FuncName"], row["Type"])].append(mutant_id)
    return result


def read_features(csv_file, mutants):
    with csv_file.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        features = {}
        for mutant_id, row in enumerate(reader, 1):
            if None in row:
                raise ValueError(f"MART feature CSV column mismatch at row {mutant_id}")
            values = {name.strip(): float(value) for name, value in row.items()
                      if name.strip() and value is not None and value.strip()}
            features[mutant_id] = {name: value for name, value in values.items()
                                   if name and math.isfinite(value)}
    if set(features) != set(mutants):
        raise ValueError("MART feature CSV row IDs do not match the post-TCE metadata")
    return features


def ir_diff(directory, program, mutant, function):
    module = directory / "0" / f"{program}.bc"
    variant = directory / str(mutant) / f"{program}.bc"
    if not variant.is_file():
        return None
    completed = subprocess.run(
        ["bash", OURS / "lib" / "runtime_exec.sh", "/usr/bin/llvm-diff-11", module, variant, function],
        capture_output=True, text=True, timeout=30,
    )
    # llvm-diff emits differences on stderr. Ignore diagnostic text and IR numbering context.
    lines = [line.strip() for line in (completed.stdout + "\n" + completed.stderr).splitlines()
             if line.lstrip().startswith(("< ", "> "))]
    if not lines:
        return None
    return "\n".join(lines)[:1900]


def select_command(executable, mutant_id):
    return [str(OURS / "dataset_construction" / "select_mutant.sh"),
            str(local(executable)), str(mutant_id)]


def materialize_ir(mart_output, program, ids, work):
    logs = work / "ir-extraction"
    logs.mkdir()
    selector = logs / "mutant-ids.txt"
    selector.write_text("".join(f"{mid}\n" for mid in ids), encoding="utf-8")
    variants = work / "sampled-ir"
    subprocess.run([
        "bash", OURS / "dataset_construction" / "bounded.sh", logs,
        OURS / "lib" / "mart_utils.sh", mart_output / f"{program}.bc",
        mart_output / f"{program}.MetaMu.bc", variants,
        "-mutant-list-file", selector, "-write-mutants-bc",
    ], check=True)
    return variants


def pair(pre, post, pre_build, post_build, program, pre_executable, post_executable, csv_file, seed, limit, work,
         *, static_only=False):
    before = source_lines(pre_build / "src" / f"{program}.c")
    after = source_lines(post_build / "src" / f"{program}.c")
    matcher = difflib.SequenceMatcher(a=before, b=after, autojunk=False)
    alignment = {pre_line + position + 1: post_line + position + 1
                 for pre_line, post_line, size in matcher.get_matching_blocks()
                 for position in range(size)}
    pre_info, post_info = metadata(pre), metadata(post)
    old, new = groups(pre_info, program, alignment), groups(post_info, program)
    features = read_features(csv_file, post_info)
    candidates = [key for key, ids in new.items() if len(ids) == len(old.get(key, ())) == 1]
    candidates.sort()
    random.Random(seed).shuffle(candidates)
    candidates = candidates[:limit * 2]
    if not candidates:
        raise ValueError("No uniquely mapped MART mutant candidates")
    if not static_only:
        variants = materialize_ir(post, program, [new[key][0] for key in candidates], work)
    for key in candidates:
        if limit <= 0:
            break
        line, _, function, operator = key
        mutant_id, pre_id = new[key][0], old[key][0]
        site = {"path": f"src/{program}.c", "line": line}
        if not static_only:
            delta = ir_diff(variants, program, mutant_id, function)
            if not delta:
                continue
            site.update(original=after[line - 1], replacement=delta, representation="llvm",
                        mart_operator=operator, function=function)
        yield {
            "id": mutant_id, "pre_id": pre_id, "in_changed_component": True,
            "features": {**features[mutant_id], "TypeMutant": operator},
            "pre_command": select_command(pre_executable, pre_id),
            "post_command": select_command(post_executable, mutant_id),
            "site": site,
        }
        limit -= 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pre", "post", "pre-build", "post-build", "pre-executable", "post-executable",
                 "features", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--program", choices=("seq", "od", "ls", "cut", "du"), required=True)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--limit", type=int, default=65)
    parser.add_argument("--static-only", action="store_true", help="Omit the LLVM diff for LLM input")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    output = local(args.output)
    if output.exists():
        parser.error(f"Choose a new output file: {output}")
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / output.name
        with staged.open("w", encoding="utf-8") as stream:
            count = 0
            for record in pair(local(args.pre), local(args.post), local(args.pre_build), local(args.post_build),
                               args.program, args.pre_executable, args.post_executable,
                               local(args.features), args.seed, args.limit, output.parent,
                               static_only=args.static_only):
                stream.write(json.dumps(record) + "\n")
                count += 1
        staged.replace(output)
    print(f"Wrote {count} unambiguous source-aligned MART mutant pairs")


if __name__ == "__main__":
    main()
