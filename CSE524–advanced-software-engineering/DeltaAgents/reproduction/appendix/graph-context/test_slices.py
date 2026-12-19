"""Regression checks for call-direction and paired diff handling."""
import unittest
from slices import Revision, anchors


def graph(edges, changed, queried):
    keys = set([changed, queried]) | {i for edge in edges for i in edge[:2]}
    nodes = {name: {"file": "sample.c", "function": name, "line": i+1, "text": name}
             for i, name in enumerate(sorted(keys))}
    rev = Revision({"nodes": nodes, "edges": edges}, {("sample.c", nodes[changed]["line"])})
    return rev.project("sample.c", nodes[queried]["line"])


class ProjectionTests(unittest.TestCase):
    def test_shared_callee_does_not_join_independent_call_sites(self):
        # Both callers use the same callee. A result may only go back to the actual callsite.
        self.assertEqual(graph([("call_A", "helper", "argument"), ("helper", "call_B", "result")],
                               "call_A", "call_B")[0]["status"], "no_path_within_12")

    def test_ascend_then_descend_through_controlling_branch(self):
        edges = [("first", "caller", "result"), ("caller", "branch", "control"),
                 ("branch", "second", "argument")]
        for changed, site, direction in [("first","second","edit"), ("second","first","site")]:
            with self.subTest(direction=direction):
                card, proof = graph(edges, changed, site)
                self.assertEqual(card["from"], direction)
                self.assertEqual(proof["nodes"], ["first","caller","branch","second"])
                self.assertEqual(proof["edges"], ["result","control","argument"])

    def test_disconnected_nodes_and_chain_over_budget(self):
        self.assertEqual(graph([], "first", "other")[0]["status"], "no_path_within_12")
        chain = [(str(i), str(i + 1), "data") for i in range(13)]
        self.assertEqual(graph(chain, "0", "12")[0]["status"], "dependency_or_call")
        self.assertEqual(graph(chain, "0", "13")[0]["status"], "no_path_within_12")

    def test_one_sided_diff_marks_only_edited_revision(self):
        changed = anchors([{"file": "x", "diff": "@@ -10,0 +11,2 @@\n+a\n+b\n@@ -20,1 +21,0 @@\n-c"}])
        self.assertEqual(changed, {"pre": {("x", 20)}, "post": {("x", 11), ("x", 12)}})


if __name__ == "__main__":
    unittest.main()
