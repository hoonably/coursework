"""Regression mutation testing over versioned interprocedural CFGs."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
import subprocess
import sys


@dataclass(frozen=True)
class Edge:
    id: str
    source: str
    target: str
    label: str
    kind: str = "normal"
    site: str | None = None

    @property
    def signature(self):
        return self.label, self.kind, self.site


class Version:
    def __init__(self, data):
        self.nodes = data["nodes"]
        self.tests = data["tests"]
        self.mutants = data["mutants"]
        self.outgoing = defaultdict(dict)
        self.edges = {}
        for spec in data["edges"]:
            edge = Edge(**spec)
            if edge.source not in self.nodes or edge.target not in self.nodes:
                raise ValueError(f"Unknown endpoint on edge {edge.id}")
            if edge.kind not in {"normal", "call", "return"}:
                raise ValueError(f"Unknown kind on edge {edge.id}")
            if (edge.kind == "normal") != (edge.site is None):
                raise ValueError(f"Only call and return edges need a site: {edge.id}")
            if edge.id in self.edges or edge.signature in self.outgoing[edge.source]:
                raise ValueError(f"Ambiguous edge ID or outgoing signature: {edge.id}")
            self.edges[edge.id] = edge
            self.outgoing[edge.source][edge.signature] = edge
        for name, test in self.tests.items():
            node = test["root"]
            if node not in self.nodes:
                raise ValueError(f"Unknown root for test {name}")
            for edge_id in test.get("trace", ()):
                edge = self.edges[edge_id]
                if edge.source != node:
                    raise ValueError(f"Disconnected trace for test {name} at {edge_id}")
                node = edge.target
        for mutant in self.mutants.values():
            if mutant["node"] not in self.nodes:
                raise ValueError(f"Unknown mutant node: {mutant['node']}")

    def trace(self, name):
        test = self.tests[name]
        return [self.edges[edge_id] for edge_id in test["trace"]]


def compare(old, current):
    """Compare outgoing edges in lockstep and stop at the first difference."""
    stack = [
        (old.tests[name]["root"], test["root"])
        for name, test in current.tests.items()
        if name in old.tests and old.nodes[old.tests[name]["root"]] == current.nodes[test["root"]]
    ]
    visited = set()
    candidates = defaultdict(set)
    reverse_candidates = defaultdict(set)
    dangerous = set()
    added_successors = set()
    while stack:
        left, right = stack.pop()
        if (left, right) in visited:
            continue
        visited.add((left, right))
        candidates[right].add(left)
        reverse_candidates[left].add(right)
        old_edges, new_edges = old.outgoing[left], current.outgoing[right]
        if new_edges.keys() - old_edges.keys():
            # A new successor can change behavior even at an old sink.
            added_successors.add(left)
        for signature, edge in old_edges.items():
            peer = new_edges.get(signature)
            if peer is None or old.nodes[edge.target] != current.nodes[peer.target]:
                dangerous.add(edge.id)
            else:
                stack.append((edge.target, peer.target))
    mapping = {
        right: left for left, right in visited
        if len(candidates[right]) == len(reverse_candidates[left]) == 1
    }
    return mapping, dangerous, added_successors


def dangerous_paths(graph, dangerous, added_successors):
    """Saturate balanced paths and build a test-root reachability query.

    A balanced summary is created by concatenation, or by enclosing a
    balanced path in a call and a return from the same invocation site.
    """
    if not dangerous and not added_successors:
        return lambda root: set()

    forward, backward = defaultdict(set), defaultdict(set)
    calls_into, returns_from = defaultdict(list), defaultdict(list)
    calls_from = defaultdict(list)
    pending = []

    def add(source, target):
        if target not in forward[source]:
            forward[source].add(target)
            backward[target].add(source)
            pending.append((source, target))

    for node in graph.nodes:
        add(node, node)
    terminals = set(added_successors)
    terminal_returns = defaultdict(set)
    for edge in graph.edges.values():
        if edge.kind == "call":
            calls_into[edge.target].append(edge)
            calls_from[edge.source].append(edge)
        elif edge.kind == "return":
            returns_from[edge.source].append(edge)
        else:
            add(edge.source, edge.target)
        if edge.id in dangerous and edge.kind != "return":
            terminals.add(edge.source)

    while pending:
        source, target = pending.pop()
        for before in tuple(backward[source]):
            add(before, target)
        for after in tuple(forward[target]):
            add(source, after)
        for call in calls_into[source]:
            for ret in returns_from[target]:
                if call.site == ret.site:
                    add(call.source, ret.target)
                    if ret.id in dangerous:
                        terminals.add(call.source)
                        terminal_returns[call.source].add((source, target))

    viable = set(terminals)
    pending = list(terminals)
    while pending:
        node = pending.pop()
        predecessors = backward[node] | {edge.source for edge in calls_into[node]}
        extra = predecessors - viable
        viable.update(extra)
        pending.extend(extra)

    def query(root):
        # Follow only prefixes that can still end at a dangerous edge.
        prefixes = set()
        summaries = set()
        work = [root] if root in viable else []
        while work:
            node = work.pop()
            if node in prefixes:
                continue
            prefixes.add(node)
            summaries.update(terminal_returns[node])
            for target in forward[node] & viable:
                summaries.add((node, target))
                work.append(target)
            work.extend(edge.target for edge in calls_from[node] if edge.target in viable)

        # Recover nodes inside balanced summaries without losing caller context.
        reached = set(prefixes)
        work = list(summaries)
        while work:
            source, target = work.pop()
            reached.update((source, target))
            children = set()
            for middle in forward[source] & backward[target]:
                children.update(((source, middle), (middle, target)))
            for call in calls_from[source]:
                for exit_node in forward[call.target]:
                    if any(ret.site == call.site and ret.target == target
                           for ret in returns_from[exit_node]):
                        children.add((call.target, exit_node))
            extra = children - summaries
            summaries.update(extra)
            work.extend(extra)
        return reached

    return query


def mutation_key(mutant, node):
    return node, mutant["operator"], mutant["location"], mutant["replacement"]


def run(current, execute, *, old=None, history=None, partial=False, mtp=False):
    """Return the new matrix and the number of executed, reused and excluded pairs."""
    if mtp and not partial:
        raise ValueError("MTP requires partial mutation testing")
    history = history or {}
    current_visits = {}
    for name, test in current.tests.items():
        counts = defaultdict(int)
        counts[test["root"]] += 1
        for edge in current.trace(name):
            counts[edge.target] += 1
        current_visits[name] = counts

    old_mutants, mapping, safe_prefix, affected = {}, {}, {}, {}
    if old is not None:
        mapping, dangerous, added_successors = compare(old, current)
        query = dangerous_paths(old, dangerous, added_successors)
        by_root = {}
        for mutant_id, mutant in old.mutants.items():
            key = mutation_key(mutant, mutant["node"])
            if key in old_mutants:
                raise ValueError(f"Ambiguous old mutant identity: {mutant_id}")
            old_mutants[key] = mutant_id
        for name in current.tests.keys() & old.tests.keys():
            root = old.tests[name]["root"]
            current_root = current.tests[name]["root"]
            if (mapping.get(current_root) != root or old.nodes[root] != current.nodes[current_root]
                    or "trace" not in old.tests[name]):
                continue
            safe = {root}
            for edge in old.trace(name):
                if edge.id in dangerous or edge.source in added_successors:
                    break
                safe.add(edge.target)
            safe_prefix[name] = safe
            if root not in by_root:
                by_root[root] = query(root)
            affected[name] = by_root[root]

    matrix = {}
    counts = dict(executed=0, reused=0, uncovered=0)
    for mutant_id, mutant in current.mutants.items():
        node = mutant["node"]
        old_node = mapping.get(node)
        previous = history.get(old_mutants.get(mutation_key(mutant, old_node)), {})
        row = matrix[mutant_id] = {}
        for name, coverage in current_visits.items():
            result = previous.get(name)
            if not coverage[node]:
                row[name] = "E"
                counts["uncovered"] += 1
            elif (result in {"K", "N"} and old_node in safe_prefix.get(name, ())
                  and old_node not in affected[name]):
                row[name] = result
                counts["reused"] += 1
            else:
                row[name] = "U"
        if partial and "K" in row.values():
            continue
        remaining = [name for name, result in row.items() if result == "U"]
        if mtp:
            remaining.sort(
                key=lambda name: (previous.get(name) == "K", current_visits[name][node]),
                reverse=True,
            )
        for name in remaining:
            result = execute(mutant_id, name)
            if result not in {"K", "N"}:
                raise ValueError(f"Expected K or N for {mutant_id}/{name}, got {result!r}")
            row[name] = result
            counts["executed"] += 1
            if partial and result == "K":
                break
    return {"matrix": matrix, **counts, "killed": sum("K" in row.values() for row in matrix.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="JSON containing current and optionally old and history")
    parser.add_argument("--partial", action="store_true", help="stop after the first kill")
    parser.add_argument("--mtp", action="store_true", help="prioritize tests in partial mode")
    parser.add_argument("--timeout", type=float, help="runner timeout in seconds")
    parser.add_argument("--runner", nargs=argparse.REMAINDER, help="command and arguments (place last)")
    args = parser.parse_args()
    if not args.runner:
        parser.error("--runner requires a command")
    if args.mtp and not args.partial:
        parser.error("--mtp requires --partial")
    try:
        with open(args.input, encoding="utf-8") as stream:
            data = json.load(stream)

        def execute(mutant, test):
            result = subprocess.run(
                args.runner, input=json.dumps({"mutant": mutant, "test": test}),
                text=True, stdout=subprocess.PIPE, check=True, timeout=args.timeout,
            )
            return result.stdout.strip()

        result = run(
            Version(data["current"]), execute,
            old=Version(data["old"]) if data.get("old") is not None else None,
            history=data.get("history"), partial=args.partial, mtp=args.mtp,
        )
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        parser.exit(1, f"remt: {error}\n")
    json.dump(result, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
