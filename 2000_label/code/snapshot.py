"""SHA-256 of every project file outside this folder. usage: snapshot.py snapshot OUT.json | snapshot.py compare BEFORE.json AFTER.json"""
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
SKIP = {".git", "__pycache__", ".pytest_cache", HERE.name}


def listing():
    for folder, names, files in os.walk(ROOT):
        names[:] = [n for n in names if n not in SKIP]
        yield from (Path(folder) / f for f in files)


def digest(path):
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            while part := f.read(1 << 22):
                h.update(part)
    except OSError as e:
        return path.relative_to(ROOT).as_posix(), f"unreadable: {type(e).__name__}"
    return path.relative_to(ROOT).as_posix(), h.hexdigest()


def snapshot(out):
    with ThreadPoolExecutor(3) as pool:
        got = dict(sorted(pool.map(digest, listing())))
    Path(out).write_text(json.dumps(got, indent=0), encoding="utf-8")
    print(len(got), "files", sum(v.startswith("unreadable") for v in got.values()), "unreadable")


def compare(a, b):
    a, b = (json.loads(Path(p).read_text(encoding="utf-8")) for p in (a, b))
    diff = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
    print(len(a), "before", len(b), "after", len(diff), "different", *diff[:40], sep="\n")
    sys.exit(bool(diff))


if __name__ == "__main__":
    snapshot(sys.argv[2]) if sys.argv[1] == "snapshot" else compare(*sys.argv[2:4])
