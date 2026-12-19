"""Load benchmark references and score native observations."""

import sys
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reproduction/main/project-20/test-reserve"))
import study
from group_baseline import JDK, references
from filtering import execute

os.environ["JAVA_HOME"] = str(JDK)
os.environ["PATH"] = str(JDK / "bin") + ":" + os.environ["PATH"]


def score_filters(pre, post, run):
    counts = dict(scheduled=0,possible=0,returned=0,skipped=0,known_skipped=0,bad_reuse=0,
                  reference_pairs=0, known_predictions=0, correct_predictions=0,
                  rerun_comparable=0,rerun_disagreements=0, witness_pairs=0, observed_witness_pairs=0,
                  relevant_selected=0, relevant_observed=0, unknown_reference=0)
    valid = {t for t,v in pre["original"].items() if v is not None}
    for key,record in run["mutants"].items():
        chosen = set(run["tests"][key])
        if chosen-valid or record["outcomes"].keys()-chosen:
            raise ValueError("Rerun outside the registered test set")
        counts["possible"]+=len(valid)
        counts["scheduled"]+=len(chosen)
        counts["skipped"]+=len(valid-chosen)
        counts["returned"]+=sum(v is not None for v in record["outcomes"].values())
        witnesses, found = 0,0
        for test in valid:
            old = pre["mutants"][key]["outcomes"].get(test)
            new = post["mutants"][key]["outcomes"].get(test)
            current = post["original"].get(test)
            if None in (old,new,current):
                counts["unknown_reference"]+=1
                continue
            counts["reference_pairs"]+=1
            expected = new!=current
            old_kill = old!=pre["original"][test]
            witness = expected and new!=old
            witnesses += int(witness)
            if test in chosen:
                observed = record["outcomes"].get(test)
                if observed is None or run["original"].get(test)!=current:
                    continue
                counts["rerun_comparable"]+=1
                counts["rerun_disagreements"]+=int(observed!=new)
                predicted = observed!=current
                found+=int(witness and observed==new)
            else:
                counts["known_skipped"]+=1
                counts["bad_reuse"]+=int(old_kill!=expected)
                predicted = old_kill
            counts["known_predictions"]+=1
            counts["correct_predictions"]+=int(predicted==expected)
        counts["witness_pairs"]+=witnesses
        counts["observed_witness_pairs"]+=found
        counts["relevant_selected"]+=int(witnesses>0)
        counts["relevant_observed"]+=int(found>0)
    return counts
