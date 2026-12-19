import json
from hashlib import sha256
from math import comb
from pathlib import Path

import numpy as np

STAGES = ("action", "future", "value")
MODES = ("full", *STAGES, "action+future", "action+value", "future+value", "action+future+value")
DATA = Path(__file__).resolve().parents[4] / "results/figure-data"


def read(path):
    return json.loads(path.read_text())


def write(path, payload):
    path.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n")


def paired_stats(items, resample):
    delta = np.array(items, float)
    lo, hi = np.percentile(delta[resample].mean(axis=1), [2.5, 97.5])
    return dict(mean=delta.mean(), ci95=[lo, hi])
