"""Build a dependence graph from GCC 4.8's source-located GIMPLE SSA dump."""
import re
from collections import defaultdict
from pathlib import PurePosixPath

FUNCTION = re.compile(r"^;; Function (\S+) \(", re.M)
BLOCK = re.compile(r"^;;   basic block (\d+),.*$", re.M)
LOC = re.compile(r"\[([^\[\]]*?)\s+:\s*(\d+)\s*(?::\s*(\d+))?\s*\]")
# A GIMPLE SSA version is unique in its function, including PHI and default defs.
VALUE = r"(?:[a-zA-Z.$][\w.$]*)?_\d+"
TOKEN = re.compile(r"(?<![\w.$])(" + VALUE + r")(?![\w.$])")
ASSIGN = re.compile(r"^#?\s*(" + VALUE + r") = (.*)$")
CALL = re.compile(r"^(?:[\w.$]+ = )?([\w.$]+) \((.*)\)(?: \[.*?\])?;$")
QUOTED = re.compile(r'''"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*\'''')
SUCCESSORS = re.compile(r"^;;    succ:[^\n]*(?:\n;;                 ?(?:EXIT|\d+)[^\n]*)*", re.M)
EXIT = 1


def postdominators(succ):
    """Termination-insensitive immediate postdominators on exit-reachable CFG."""
    parents = defaultdict(set)
    for block, successors in succ.items():
        for dest in successors or [EXIT]:
            parents[dest].add(block)
    live, stack = {EXIT}, [EXIT]
    while stack:
        for node in parents[stack.pop()] - live:
            live.add(node)
            stack.append(node)
    full = sum(1 << i for i in live)
    masks = {i: full for i in live}
    masks[EXIT] = 1 << EXIT
    order = sorted(live - {EXIT}, reverse=True)
    changed = True
    while changed:
        changed = False
        for b in order:
            mask = full
            for dest in succ[b] or [EXIT]:
                if dest in live:
                    mask &= masks[dest]
            mask |= 1 << b
            if mask != masks[b]:
                masks[b] = mask
                changed = True
    return {b: max((p for p in live if p != b and masks[b] & (1 << p)),
                   key=lambda p: masks[p].bit_count()) for b in order}


def values(statement):
    return TOKEN.findall(QUOTED.sub("", statement))


def arguments(expr):
    """Split GIMPLE arguments, preserving nested casts and quoted commas."""
    clean = QUOTED.sub(lambda m: 'x' * len(m.group()), expr)
    parts, start, depth = [], 0, 0
    for i, char in enumerate(clean):
        if char == "," and depth == 0:
            parts.append(expr[start:i].strip())
            start = i + 1
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
    if expr[start:].strip():
        parts.append(expr[start:].strip())
    return parts


class Graph:
    def __init__(self):
        self.nodes = {}
        self.edges = set()
        self.functions = {}
        self.calls = []

    def edge(self, a, b, kind):
        # Self dependencies represent e.g. loop-carried control or values.
        self.edges.add((a, b, kind))

    def add_unit(self, unit, source, dump):
        source_lines = source.splitlines()
        matches = list(FUNCTION.finditer(dump))
        for h, nxt in zip(matches, [*matches[1:], None]):
            body = dump[h.end(): nxt.start() if nxt else None]
            # GCC can also emit standalone system-header/gnulib inline functions.
            if f"[{PurePosixPath(unit).name} :" not in body:
                continue
            self.add_function(unit, source, source_lines, h[1], body)

    def add_function(self, unit, source, lines, fn, body):
        prefix = f"{unit}:{fn}"
        entry = prefix + ":entry"
        base = PurePosixPath(unit).name

        def add(node, line, column, ir):
            anchored = 0 < line <= len(lines)
            self.nodes[node] = {"file": unit, "function": fn,
                                "line": line if anchored else 0, "end_line": line if anchored else 0,
                                "column": column if anchored else 0,
                                "text": lines[line - 1].strip() if anchored else ir, "ir": ir}

        add(entry, 0, 0, "function entry " + fn)
        signature = re.search(r"^" + re.escape(fn) + r" \((.*)\)$", body, re.M)
        params = []
        if signature:
            for arg in arguments(signature[1]):
                name = re.search(r"(\w+)\s*(?:\[[^\]]*\])?$", arg)
                if name and name[1] != "void":
                    param = prefix + ":param:" + name[1]
                    add(param, 0, 0, "parameter " + name[1])
                    params.append((name[1], param))
        definitions, uses, calls, returns = {}, [], [], []
        blocks, succ, guards = {}, {}, {}
        headers = list(BLOCK.finditer(body))
        for hdr, nxt in zip(headers, [*headers[1:], None]):
            b = int(hdr[1])
            chunk = body[hdr.end():nxt.start() if nxt else None]
            successors = SUCCESSORS.search(chunk)
            if not successors:
                raise ValueError(f"GCC successor list missing at {prefix} block {b}")
            targets = re.findall(r"^;;(?:    succ:|\s{10,})\s*(EXIT|\d+)\b", successors[0], re.M)
            succ[b] = [EXIT if x == "EXIT" else int(x) for x in targets]
            block = blocks[b] = []
            memory = ""
            location = None
            for raw in chunk[:successors.start()].splitlines():
                if not raw.startswith("  "):
                    continue
                raw = raw.strip()
                loc = LOC.match(raw)
                ir = LOC.sub("", raw).strip()
                if not ir or ir.startswith(("# DEBUG", "goto <bb", "else", "//", "<L")):
                    continue
                if re.match(r"^# (?:\.MEM_\d+ = VDEF|VUSE) <", ir):
                    memory = ir
                    location = loc
                    continue
                if ir.startswith("#") and " = PHI <" not in ir:
                    continue
                # A PHI's incoming locations belong to definitions, not to the PHI.
                actual = location if location and location[1].strip() == base else loc
                line = int(actual[2]) if actual and actual[1].strip() == base else 0
                column = int(actual[3] or "0") if actual and line else 0
                node = f"{prefix}:b{b}s{len(block)}"
                add(node, line, column, ir)
                block.append(node)
                for expression in (ir, memory):
                    match = ASSIGN.match(expression)
                    if match:
                        definitions[match[1]] = node
                        expression = match[2]
                    uses.append((node, values(expression)))
                if ir.startswith(("if (", "switch (")):
                    guards[b] = node
                if ir.startswith("return"):
                    returns.append(node)
                call = CALL.match(ir)
                if call:
                    calls.append((node, call[1], arguments(call[2])))
                memory, location = "", None
            if not block:
                node = f"{prefix}:b{b}s0"
                add(node, 0, 0, f"basic block {b}")
                block.append(node)
        if not blocks:
            raise ValueError("Function without GCC basic blocks: " + prefix)
        self.edge(entry, blocks[min(blocks)][0], "cfg")
        for b, block in blocks.items():
            for a, destination in zip(block, block[1:]):
                self.edge(a, destination, "cfg")
            for dest in succ[b]:
                if dest != EXIT:
                    self.edge(block[-1], blocks[dest][0], "cfg")
        # Ferrante et al.: for each branch edge A->B, walk B up the postdominator
        # tree until ipdom(A). Nodes on that walk depend on A's branch outcome.
        ipdom = postdominators(succ)
        for b, targets in succ.items():
            if len(targets) < 2 or b not in ipdom:
                continue
            for runner in targets:
                while runner != ipdom[b] and runner in ipdom:
                    for dependent in blocks[runner]:
                        self.edge(guards.get(b, blocks[b][-1]), dependent, "control")
                    runner = ipdom[runner]

        formal = dict(params)
        def definition(value):
            return definitions.get(value) or formal.get(value.rsplit("_", 1)[0])

        for node, refs in uses:
            for val in refs:
                defining = definition(val)
                if defining:
                    self.edge(defining, node, "data")
        decl = re.search(r"(?m)^" + re.escape(fn) + r"\s*\(", source)
        external = False
        if decl:
            declaration = re.split(r"[;{}]", source[:decl.start()])[-1]
            declaration = re.sub(r"/\*.*?\*/", "", declaration, flags=re.S)
            external = not re.search(r"\bstatic\b", declaration)
        self.functions[unit, fn] = (entry, [node for _, node in params], returns, external)
        for node, callee, args in calls:
            actuals = [{v for token in values(arg) if (v := definition(token))} for arg in args]
            self.calls.append((unit, callee, node, actuals))

    def finish(self, meta):
        by_name = defaultdict(list)
        for (unit, fn), info in self.functions.items():
            if info[3]:
                by_name[fn].append(info)
        for unit, callee, node, args in self.calls:
            possible = by_name[callee]
            info = self.functions.get((unit, callee))
            if info is None and len(possible) == 1:
                info = possible[0]
            if info:
                entry, params, returns, _ = info
                self.edge(node, entry, "call")
                for defs, formal in zip(args, params):
                    for actual in defs or {node}:
                        self.edge(actual, formal, "argument")
                for ret in returns:
                    self.edge(ret, node, "return")
        meta["functions"] = len(self.functions)
        return {"meta": meta, "nodes": self.nodes, "edges": sorted(self.edges)}
