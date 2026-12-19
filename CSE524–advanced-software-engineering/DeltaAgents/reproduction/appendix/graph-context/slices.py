"""Project compiler graphs onto frozen edit lines and paired mutant locations."""
import argparse
from collections import Counter, defaultdict, deque
import gzip
import hashlib
import json
from pathlib import Path
import re
import tarfile
import time

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / ".local/datasets/mutation-selection/graph-50"
BUNDLE = ROOT / "datasets/cohort-50"
CARDS = ROOT / "docs/final-evaluation/sol-rip-50/inputs.json.gz"
HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
DEP = {"data", "argument", "result", "control", "call", "return"}
FLOW = {"cfg", "cfg_exception", "call", "return"}
LIMIT = 12


def load(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as stream:
        return json.load(stream)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    temporary.replace(path)


def anchors(diffs):
    """Walk every hunk in the archived production-file diffs, including one-sided edits."""
    lines = {"pre": set(), "post": set()}
    for patch in diffs:
        loc = patch["file"]
        remain = [0, 0]
        for row in patch["diff"].split("\n"):
            match = HUNK.match(row)
            if match:
                if any(remain):
                    raise ValueError(f"Incomplete hunk in {loc}")
                old, count_old, new, count_new = match.groups()
                pos = [int(old), int(new)]
                remain = [int(count_old or 1), int(count_new or 1)]
                continue
            side = row[:1]
            if side == "-":
                lines["pre"].add((loc, pos[0]))
            elif side == "+":
                lines["post"].add((loc, pos[1]))
            elif side != " ":
                if not row and not any(remain):
                    continue
                raise ValueError(f"Invalid diff line in {loc}: {row!r}")
            for i in ({"-": (0,), "+": (1,), " ": (0, 1)}[side]):
                pos[i] += 1
                remain[i] -= 1
        if any(remain):
            raise ValueError(f"Incomplete last hunk in {loc}")
    return lines


class Revision:
    def __init__(self, graph, edit_lines):
        self.nodes = graph["nodes"]
        self.changed = edit_lines
        self.locations = defaultdict(list)
        for ident, node in sorted(self.nodes.items()):
            if node["line"] > 0 and not node.get("virtual"):
                self.locations[node["file"], node["line"]].append(ident)
        self.seeds = {i for loc in edit_lines for i in self.locations.get(loc, ())}
        self.adj = [defaultdict(list), defaultdict(list)]
        self.edges = set()
        for src, dst, kind in graph["edges"]:
            if kind not in DEP | FLOW:
                raise ValueError(f"Unrecognized edge kind {kind}")
            if src not in self.nodes or dst not in self.nodes:
                raise ValueError("Dangling compiler graph endpoint")
            self.edges.add((src, dst, kind))
        for src, dst, kind in sorted(self.edges):
            self.adj[0][src].append((kind, dst))
            self.adj[1][dst].append((kind, src))
        self.searches = [(mode, reverse, self.search(reverse, allowed))
                         for mode, allowed in (("dependency_or_call", DEP), ("control_flow", FLOW))
                         for reverse in (False, True)]

    def search(self, reverse, kinds):
        # A return from a callee may otherwise jump to a different caller in the raw
        # context-insensitive graph. Paths may ascend then descend, never leave
        # a callee they just entered. Balanced excursions are deliberately omitted.
        descend = {"return", "result"} if reverse else {"argument", "call"}
        ascend = {"argument", "call"} if reverse else {"return", "result"}
        tree = {(seed, False): (0, None, None) for seed in self.seeds}
        queue = deque(sorted(tree))
        while queue:
            current = queue.popleft()
            distance = tree[current][0]
            if distance >= LIMIT:
                continue
            node, entered = current
            for kind, other in self.adj[reverse].get(node, ()):
                if kind not in kinds or (entered and kind in ascend):
                    continue
                state = (other, entered or kind in descend)
                if state not in tree:
                    tree[state] = (distance + 1, current, kind)
                    queue.append(state)
        return tree

    def project(self, file, line):
        sites = self.locations.get((file, line), [])
        if not sites:
            return {"status": "unmapped_site"}, None
        if not self.seeds:
            return {"status": "no_mapped_edit"}, None
        # Prefer a dependence/call path to a control-flow path, then shortest, then forward.
        for mode in ("dependency_or_call", "control_flow"):
            choices = [(tree[state][0], reverse, state, tree) for name, reverse, tree in self.searches
                       if name == mode for node in sites for state in ((node, False), (node, True)) if state in tree]
            if not choices:
                continue
            _, reverse, site, tree = min(choices, key=lambda v: v[:3])
            trail = [site]
            kinds = []
            while tree[trail[-1]][1] is not None:
                _, parent, kind = tree[trail[-1]]
                trail.append(parent)
                kinds.append(kind)
            trail = [state[0] for state in trail]
            if trail[-1] not in self.seeds:
                raise ValueError("Invalid edit endpoint")
            if not reverse:
                trail.reverse()
                kinds.reverse()
            for a, b, k in zip(trail, trail[1:], kinds):
                if (a, b, k) not in self.edges:
                    raise ValueError("Witness edge absent from compiler graph")
            if len(kinds) == 0:
                mode = "same_compiled_location"
            signature = [(self.nodes[n]["file"], self.nodes[n]["function"], self.nodes[n]["line"]) for n in trail]
            # Retain every edge in order. Names and line numbers preserve cross-method steps.
            endpoints = []
            previous = None
            for f, fn, number in signature:
                prefix = f"{Path(f).name}/{fn}@" if previous != (f, fn) else ""
                endpoints.append(prefix + str(number))
                previous = (f, fn)
            desc = {"status": mode, "from": "site" if reverse else "edit",
                    "nodes": endpoints, "edges": kinds}
            edit = self.nodes[trail[-1] if reverse else trail[0]]
            text = " ".join(edit["text"].split())
            desc["edit_text"] = text[:100]
            return desc, {"nodes": trail, "edges": kinds, "from": desc["from"]}
        return {"status": "no_path_within_12"}, None


def build(case, plan, cards):
    uid = case["post"]
    ids = {row["id"] for row in plan["candidates"]}
    if ids != set(cards) or len(ids) != case["size"]:
        raise ValueError("Frozen candidate universe differs")
    edits = anchors(plan["diffs"])
    evidence = {key: {} for key in sorted(ids)}
    proofs = {key: {} for key in sorted(ids)}
    audit = {"case": case["case"], "post": uid, "project": case["project"], "sides": {}}
    for side, snapshot in (("pre", "before"), ("post", "after")):
        path = CACHE / "graphs" / uid / (side + ".json.gz")
        start = time.monotonic()
        graph = load(path)
        revision = Revision(graph, edits[side])
        counts = Counter()
        cross_method = 0
        for ident in sorted(ids):
            card = cards[ident]
            row, proof = revision.project(card["file"], card[snapshot]["anchor"])
            counts[row["status"]] += 1
            if proof:
                proofs[ident][side] = proof
                cross_method += len({(revision.nodes[n]["file"],revision.nodes[n]["function"])
                                     for n in proof["nodes"]}) > 1
            evidence[ident][side] = row
        audit["sides"][side] = dict(revision=plan[side], graph_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                   source_edits=len(edits[side]), mapped_edit_lines=sum(bool(revision.locations.get(loc)) for loc in edits[side]),
                                   nodes=len(graph["nodes"]), edges=len(revision.edges), status=dict(counts), cross_method=cross_method,
                                   slice_seconds=time.monotonic()-start, compiler=graph.get("meta", {}))
    save(CACHE / "proofs" / (uid + ".json"), proofs)
    save(CACHE / "audit" / (uid + ".json"), audit)
    # This is the producer's completion marker; workers only consume complete paired graphs.
    save(CACHE / "evidence" / (uid + ".json"), evidence)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ready-only", action="store_true", help="Skip cases still being compiled")
    parser.add_argument("--post", action="append")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    manifest = load(BUNDLE / "manifest.json")
    cases = [c for c in manifest["cases"] if not args.post or c["post"] in args.post]
    cards = load(CARDS)
    with tarfile.open(BUNDLE / manifest["archive"]["path"]) as tar:
        for case in cases:
            uid = case["post"]
            if not args.force and (CACHE / "evidence" / (uid + ".json")).is_file():
                continue
            if args.ready_only and any(not (CACHE / "graphs" / uid / (s+".json.gz")).is_file() for s in ("pre","post")):
                continue
            plan = json.load(tar.extractfile(case["path"] + "/plan.json"))
            audit = build(case, plan, cards[uid]["cards"])
            print(case["project"], case["case"], [s["status"] for s in audit["sides"].values()], flush=True)


if __name__ == "__main__":
    main()
