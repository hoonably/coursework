"""Extract selected files from the authors' uncompressed TAR on Google Drive."""

import argparse
import fnmatch
import io
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from urllib.request import Request, urlopen


URL = (
    "https://drive.usercontent.google.com/download"
    "?id=1j6cuNaGKZmvNsbB1A489K0PG6pLj8svY&export=download&confirm=t"
)
ARCHIVE_SIZE = 63_775_365_120


class RemoteTar(io.RawIOBase):
    def __init__(self):
        self.position = 0
        self.window_start = 0
        self.window = b""

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: ARCHIVE_SIZE}
        self.position = base[whence] + offset
        return self.position

    def tell(self):
        return self.position

    def read(self, size=-1):
        if size < 0:
            raise ValueError("Unbounded reads are unsupported")
        if size == 0 or self.position >= ARCHIVE_SIZE:
            return b""
        size = min(size, ARCHIVE_SIZE - self.position)
        start = self.position - self.window_start
        if start < 0 or start + size > len(self.window):
            end = min(self.position + max(size, 1024 * 1024), ARCHIVE_SIZE) - 1
            request = Request(URL, headers={"Range": f"bytes={self.position}-{end}"})
            with urlopen(request, timeout=60) as response:
                expected = f"bytes {self.position}-{end}/{ARCHIVE_SIZE}"
                if response.status != 206 or response.headers.get("Content-Range") != expected:
                    raise OSError(f"Expected {expected}, received {response.headers.get('Content-Range')}")
                self.window = response.read()
                if len(self.window) != end - self.position + 1:
                    raise OSError("Incomplete archive range")
            self.window_start = self.position
            start = 0
        self.position += size
        return self.window[start:start + size]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", nargs="*", default=[])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "artifact")
    args = parser.parse_args()
    destination = args.output.resolve()

    with RemoteTar() as remote, tarfile.open(fileobj=remote, mode="r:") as archive:
        for index, member in enumerate(archive):
            if args.limit is not None and index >= args.limit:
                break
            if not args.extract or any(fnmatch.fnmatchcase(member.name, p) for p in args.extract):
                print(f"{member.offset:>12} {member.size:>12} {member.name}", flush=True)
            if not member.isfile() or not any(fnmatch.fnmatchcase(member.name, p) for p in args.extract):
                continue
            target = destination.joinpath(*PurePosixPath(member.name).parts).resolve()
            if not target.is_relative_to(destination):
                raise ValueError(f"Unsafe archive member: {member.name}")
            if target.is_file() and target.stat().st_size == member.size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + ".partial")
            with archive.extractfile(member) as source, partial.open("wb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
            partial.replace(target)


if __name__ == "__main__":
    main()
