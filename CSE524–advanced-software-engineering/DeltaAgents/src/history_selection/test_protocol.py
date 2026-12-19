import tempfile
import unittest
import json
from pathlib import Path

from cli_cases import filesystem_state
from evaluation import labels
from consensus import agree
from selection import diversify, family, neural
from filtering import filter_plans


class ProtocolTest(unittest.TestCase):
    def test_registered_and_regenerated_context_produce_identical_prompts(self):
        class Recorder:
            def scores(self, prompts, *args):
                return [0.0] * len(prompts), {}

        row = dict(file="src/seq.c", function="main", line=1, column=3, original="<",
                   replacement="<=", context="a < b", changed_context="b = 3", distance=1,
                   structure={"operand_names":["a","b"],"control_edges":[]}, id="m")
        plan = {"post":"a"*40,"language":"C","candidates":[row],"diffs":[{"file":row["file"],"diff":"+b = 3"}]}
        test = "seq/000 1"
        vec = {"m":{"reached":(test,),"killed":(),"unknown":()}}
        pre = {"original":{test:"ok"}}
        def prompts(value):
            rank = neural(value,vec,Recorder(),modes=("no_history","raw_history","grouped_history"))
            _, filters = filter_plans(value,None,pre,vec,["m"],[],Recorder())
            return rank["prompts"], {k:v["prompts"] for k,v in filters.items()}
        self.assertEqual(prompts(plan),prompts(json.loads(json.dumps(plan,sort_keys=True))))

    def test_unreadable_output_keeps_observed_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            file = base/"new"
            file.write_bytes(b"copied")
            file.chmod(0)
            sub = base/"sub"
            sub.mkdir()
            (sub/"file").write_bytes(b"x")
            sub.chmod(0)
            result = filesystem_state(base)
            self.assertEqual(result["new"][0],0)
            self.assertEqual(result["sub"],["directory",0])
            self.assertIn("sub/file",result)

    def test_witness_requires_both_comparisons_on_one_test(self):
        pre = {"original":{"t":"A","u":"A","ignored":None},
               "mutants":{"same":{"outcomes":{"t":"B","u":"A"}},
                          "yes":{"outcomes":{"t":"B","u":"A"}},
                          "missing":{"outcomes":{"t":"A"}}}}
        post = {"original":{"t":"A","u":"A","ignored":None},
                "mutants":{"same":{"outcomes":{"t":"B","u":"A"}},
                           "yes":{"outcomes":{"t":"C"}},
                           "missing":{"outcomes":{"t":"A","u":"A"}}}}
        truth = labels(pre,post)
        self.assertIs(truth["same"]["relevant"],False)
        self.assertEqual(truth["yes"],{"relevant":True,"witnesses":["t"]})
        self.assertIsNone(truth["missing"]["relevant"])

    def test_disagreement_is_unknown_and_parent_denominator_stays_fixed(self):
        first = {"original":{"t":"a","u":"b"}, "mutants":{"m":{"outcomes":{"t":"c","u":"c"}}}}
        second = {"original":{"t":"a","u":"d"}, "mutants":{"m":{"outcomes":{"t":"b","u":"c"}}}}
        before,counts = agree(first,second,"pre")
        after,_ = agree(first,second,"post")
        self.assertEqual(before["original"],first["original"])
        self.assertEqual(counts["different_known_pairs"],1)
        self.assertEqual(counts["unstable_originals"],1)
        self.assertIsNone(labels(before,after)["m"]["relevant"])

    def test_repeat_evidence_groups_cannot_crowd_out_distinct_groups(self):
        empty = dict(killed=(),reached=(),unknown=("t",))
        self.assertNotEqual(family(empty,"a"),family(empty,"b"))
        self.assertEqual(diversify(["a","b","c"],{"a":1,"b":1,"c":2}),["a","c","b"])


if __name__=="__main__":
    unittest.main()
