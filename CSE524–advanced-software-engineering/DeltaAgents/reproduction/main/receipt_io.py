"""Read, write and compact native test observations."""
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

def read_gzip(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def save_bundle(path, data):
    # Deterministic, atomic gzip export so a failed pack cannot corrupt the bundle.
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / "bundle.gz"
        with temporary.open("wb") as file:
            with gzip.GzipFile(fileobj=file, mode="wb", filename="", mtime=0) as compressed:
                compressed.write(json.dumps(data, sort_keys=True, separators=(",", ":")).encode())
        temporary.replace(path)


def compact_observation(native):
    return {"original": native["original"],
            "mutants": {m: {"outcomes": row["outcomes"]} for m, row in native["mutants"].items()}}
