"""Pack just the nine report runs. Keep earlier trials out of the paper bundle."""

import gzip
import io
import tarfile
from collections import Counter

from tables import HERE, NAMES, OUT, calculate, paths, read, study, write


def records(root):
    files = set()
    for arm in NAMES:
        base, names, clock = paths(root, arm)
        files.add(base / (clock + ".json"))
        for c in study.cases():
            folder = base / c["case"]
            files.update(folder / (n + ".json") for n in names)
            if arm == "compact":
                files.update(folder.glob("live-*.json"))
            if arm == "broad":
                files.update(folder.glob("*.json"))
    files.update((root / "comparators/answers").glob("*.json"))
    files.update((root / "control").glob("*.json"))
    return sorted(files)


def pack(root):
    stats = Counter()
    target = HERE / "paper-runs.tar.gz"
    with (
        open(target.with_suffix(".tmp"), "wb") as fh,
        gzip.GzipFile(fileobj=fh, mode="wb", mtime=0, filename="") as gz,
        tarfile.open(fileobj=gz, mode="w|") as archive,
    ):
        for path in records(root):
            data = path.read_bytes()
            d = read(path)
            if "usage" in d:
                assert set(d) == {
                    "digest",
                    "answer",
                    "usage",
                    "tier",
                    "elapsed",
                    "attempts",
                }
                assert d["tier"] == "fast"
                stats[
                    path.parent.name
                    if path.parent.name in ("control", "answers")
                    else "compact"
                    if path.name.startswith("live-")
                    else "broad"
                ] += 1
            assert not any(
                s in data
                for s in (b"Authorization", b"Bearer ", b"sk-proj-", b"/home/hoon/")
            )
            entry = tarfile.TarInfo(str(path.relative_to(root)))
            entry.size = len(data)
            archive.addfile(entry, io.BytesIO(data))
    print("Model requests", stats)
    assert (
        stats["answers"] == 153 and stats["control"] == 171 and stats["compact"] == 100
    )
    target.with_suffix(".tmp").replace(target)


if __name__ == "__main__":
    results = calculate(OUT)
    pack(OUT)
    write(HERE / "results.json", results)
