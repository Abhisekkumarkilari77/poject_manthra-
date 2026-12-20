from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT / "results/foundation/manifests/current_snapshot.csv"
PROTECTED_DIRS = ("src", "scripts", "configs", "docs", "models", "tests")


def files_in_scope():
    files = []
    for name in PROTECTED_DIRS:
        base = ROOT / name
        if base.exists():
            files.extend(
                path
                for path in base.rglob("*")
                if path.is_file() and "__pycache__" not in path.parts
            )
    return sorted(files, key=lambda path: path.relative_to(ROOT).as_posix())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def capture() -> None:
    paths = files_in_scope()
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("file_path", "file_size", "sha256"),
        )
        writer.writeheader()
        for path in paths:
            writer.writerow(
                {
                    "file_path": path.relative_to(ROOT).as_posix(),
                    "file_size": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    print(f"Captured {len(paths)} files in {MANIFEST}")


def verify() -> int:
    with MANIFEST.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    expected = {row["file_path"]: row for row in rows}
    actual_paths = {
        path.relative_to(ROOT).as_posix(): path for path in files_in_scope()
    }

    added = sorted(actual_paths.keys() - expected.keys())
    missing = sorted(expected.keys() - actual_paths.keys())
    changed = []
    for name in sorted(actual_paths.keys() & expected.keys()):
        path = actual_paths[name]
        row = expected[name]
        if (
            path.stat().st_size != int(row["file_size"])
            or sha256_file(path) != row["sha256"]
        ):
            changed.append(name)

    if added or missing or changed:
        for label, paths in (("Added", added), ("Missing", missing), ("Changed", changed)):
            for name in paths:
                print(f"{label}: {name}")
        return 1

    print(f"Verified current snapshot: {len(expected)} files")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Capture or verify a current source snapshot without replacing Phase 0."
    )
    parser.add_argument("action", choices=("capture", "verify"))
    args = parser.parse_args()
    if args.action == "capture":
        capture()
        return 0
    return verify()


if __name__ == "__main__":
    sys.exit(main())
