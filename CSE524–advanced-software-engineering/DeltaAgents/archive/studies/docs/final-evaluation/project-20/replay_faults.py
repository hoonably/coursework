"""Recompute APFD for the pinned project cases from signed ranking receipts."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src/ours/graph_context"))
from model_results import REPORT, audit_inputs, fault_replay, original, records


def main():
    cases = {v["post"] for v in json.loads((HERE / "commits.json").read_text())}
    inputs = audit_inputs()
    model_rows, members = records(inputs, original.compressed(REPORT / "model-receipts.json.gz"))
    orders = {}
    for method, rows in model_rows.items():
        grades = {uid: {} for uid in inputs[0]}
        for key, row in rows.items():
            uid = key.split("/")[0]
            ids = members[method.split("_")[1]][key]
            grades[uid].update(zip(ids, map(int, row["answer"]["grades"]), strict=True))
        orders[method] = {}
        for uid, case in inputs[0].items():
            order = case["order"]
            if set(order) != grades[uid].keys():
                raise ValueError(f"Ranking coverage changed for {method}/{uid}")
            orders[method][uid] = sorted(order, key=lambda ident: -grades[uid][ident])
    print(json.dumps(fault_replay(orders, commits=cases), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
