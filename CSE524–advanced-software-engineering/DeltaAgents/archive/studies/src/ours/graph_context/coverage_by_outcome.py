"""Join the frozen graph-input coverage to confirmed outcomes after model inputs are sealed."""
from collections import Counter
import gzip
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[3]


def summarize():
    cohort = ROOT / "datasets/cohort-50"
    manifest = json.loads((cohort / "manifest.json").read_bytes())
    inputs = ROOT / "docs/final-evaluation/graph-50/graph-evidence.json.gz"
    with gzip.open(inputs) as f:
        evidence = json.load(f)
    summaries = {}
    with tarfile.open(cohort / manifest["archive"]["path"]) as tar:
        for case in manifest["cases"]:
            labels = json.load(tar.extractfile(case["path"] + "/labels.json"))
            cards = evidence[case["post"]]
            if cards.keys() != labels.keys():
                raise ValueError("Candidate set differs from frozen reference")
            for ident, pair in cards.items():
                group = ("path" if any("nodes" in card for card in pair.values()) else
                         "unmapped" if all(card["status"] == "unmapped_site" for card in pair.values()) else
                         "mapped_without_path")
                state = {True: "confirmed", False: "complete_without_witness", None: "unresolved"}[labels[ident]["relevant"]]
                subsets = ["all", case["project"]]
                if (case["project"], case["case"]) != ("coreutils-18", "12"):
                    subsets.append("without_coreutils_12")
                for subset in subsets:
                    summaries.setdefault(subset, {}).setdefault(group, Counter())[state] += 1
    return summaries


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2, sort_keys=True))
