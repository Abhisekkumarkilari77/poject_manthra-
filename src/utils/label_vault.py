"""Keep target labels closed until every model output is saved and hashed (Gap 7).

`DataSplit.role` only protects code that asks. A SealedLabels object put in place of `y` fails for any
code that touches it, including a direct `model.fit(X, y)`.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from src.utils.leakage import DataSplit, LeakageError, audit


def file_sha256(path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class SealedLabels:
    """Labels that stay on disk. Only `open(lock)` returns them."""

    def __init__(self, path, key: str | None = None, name: str = "target"):
        self.path, self.key, self.name = Path(path), key, name

    def _refuse(self, *_, **__):
        raise LeakageError(f"Labels of '{self.name}' are sealed. Save and lock all outputs first.")

    __array__ = __getitem__ = __iter__ = __len__ = __eq__ = __ne__ = _refuse
    __hash__ = None

    def describe(self) -> dict:
        return dict(name=self.name, path=self.path.as_posix(), key=self.key, sha256=file_sha256(self.path))

    def open(self, lock) -> np.ndarray:
        """Return the labels only if the lock names them and no locked output has changed."""
        lock = Path(lock)
        if not lock.exists():
            self._refuse()
        data = json.loads(lock.read_text(encoding="utf-8"))
        if self.describe() not in data["labels"]:
            raise LeakageError(f"Lock does not cover the labels of '{self.name}'")
        for path, expected in data["outputs"].items():
            if not Path(path).exists() or file_sha256(path) != expected:
                raise LeakageError(f"Output changed after locking: {path}")
        with self.path.open("rb") as f:
            loaded = np.load(f, allow_pickle=False)
            labels = np.asarray(loaded[self.key] if self.key else loaded)
        audit("final_evaluation", DataSplit(self.name, "target_test", None, labels))
        return labels


def write_lock(path, labels: list[SealedLabels], outputs: list) -> Path:
    """Record hashes of saved outputs. An existing lock is never overwritten."""
    if not outputs:
        raise LeakageError("Nothing to lock")
    payload = dict(labels=[s.describe() for s in labels],
                   outputs={Path(p).as_posix(): file_sha256(p) for p in outputs})
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)
    return Path(path)


def assert_disjoint(partitions: dict) -> dict:
    """Raise if any row or group identifier appears in two partitions."""
    names = list(partitions)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = np.intersect1d(np.asarray(partitions[a]), np.asarray(partitions[b]))
            if len(shared):
                raise LeakageError(f"{len(shared)} identifiers appear in both '{a}' and '{b}', e.g. {shared[0]}")
    return {k: int(len(v)) for k, v in partitions.items()}
