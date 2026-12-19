"""Extract the source-level MuDelta feature subset for the frozen cohort."""

from collections import Counter
from functools import lru_cache

import numpy as np

from cohort_data import CACHE, PROJECTS, cli_repository
from cohort import OPS, edits, git, parser_for, walk


CONDITIONAL = {"if_statement", "while_statement", "for_statement", "do_statement",
               "switch_statement", "switch_expression", "conditional_expression", "ternary_expression"}
STATIC_COLUMNS = (
    "Complexity", "NumTieDeps", "AstNumParents", "AstChildHasIdentifier",
    "AstChildHasLiteral", "AstChildHasOperator", "NumHunks", "MutantOnModification",
    "NumConditional", "ChangesCondition",
    *(f"TypeAstParent_bit_{i}" for i in range(16)),
    *(f"TypeMutant_{op}" for op in sorted(OPS)),
)


def candidate_static(case, plan, repo=None):
    """Extract the source-level subset of MuDelta Fig. 3 and 4 using C/Java syntax."""
    if repo is None:
        project = case["project"]
        repo = CACHE / project / "source.git" if project in PROJECTS else cli_repository()
    parser = parser_for(plan["language"])
    root = case.get("java_source", "src" if case["project"] == PROJECTS[0] else "src/main/java")
    change = git(repo, "diff", "--no-ext-diff", "--no-textconv", "--no-renames",
                 "--unified=3", plan["pre"], plan["post"], "--", root)
    hunks = sum(line.startswith(b"@@ ") for line in change.splitlines())
    changed = {}
    path = None
    for line in change.splitlines():
        if line.startswith(b"+++ "):
            path = line[6:].decode() if line.startswith(b"+++ b/") else None
        elif line.startswith(b"@@ "):
            bounds = line.split()[2][1:].split(b",")
            next_line = int(bounds[0]) - 1
        elif path and line.startswith(b"+"):
            changed.setdefault(path, set()).add(next_line)
            next_line += 1
        elif path and line.startswith(b" "):
            next_line += 1

    @lru_cache(maxsize=None)
    def blob(path):
        return git(repo, "show", f"{plan['post']}:{path}")

    altered_conditions = 0
    edits_to_condition = False
    for path, lines in changed.items():
        if not path.endswith(".c" if plan["language"] == "C" else ".java"):
            continue
        for node in walk(parser.parse(blob(path)).root_node):
            if node.type not in CONDITIONAL:
                continue
            first, last = node.start_point.row, node.end_point.row
            if any(first <= line <= last for line in lines):
                altered_conditions += 1
            condition = node.child_by_field_name("condition")
            if condition and any(condition.start_point.row <= line <= condition.end_point.row for line in lines):
                edits_to_condition = True

    nodes = {}
    counts = Counter()
    expr_counts = Counter()
    for row in plan["candidates"]:
        path = row["file"]
        if path not in nodes:
            nodes[path] = edits(parser, blob(path))
        _, op, offset, expr, _ = nodes[path][row["line"] - 1, row["column"]]
        if (op, offset) != (row["original"], row["after_byte"]):
            raise ValueError(f"Candidate site changed: {row['id']}")
        statement = expr
        while statement.parent and not (statement.type.endswith("_statement") or
                                        statement.type in ("declaration", "local_variable_declaration")):
            statement = statement.parent
        counts[path, statement.start_byte] += 1
        expr_counts[path, expr.start_byte, expr.end_byte] += 1
        nodes[row["id"]] = expr, statement
    matrix = []
    for row in plan["candidates"]:
        expr, statement = nodes[row["id"]]
        depth, parent = 0, expr.parent
        while parent:
            depth += 1
            parent = parent.parent
        children = expr.named_children
        path = row["file"]
        type_code = expr.parent.grammar_id if expr.parent else 0
        if type_code >= 2 ** 16:
            raise ValueError("AST grammar type exceeds fixed encoding")
        matrix.append([
            counts[path, statement.start_byte], expr_counts[path, expr.start_byte, expr.end_byte], depth,
            any(n.type in ("identifier", "field_identifier") for n in children),
            any("literal" in n.type or n.type in ("true", "false", "null") for n in children),
            any(n.child_by_field_name("operator") is not None for n in children),
            hunks, any(statement.start_point.row <= line <= statement.end_point.row for line in changed.get(path, ())),
            altered_conditions, edits_to_condition,
            *((type_code >> bit) & 1 for bit in range(16)),
            *(row["original"] == op for op in sorted(OPS)),
        ])
    return np.asarray(matrix, dtype=np.float32)


