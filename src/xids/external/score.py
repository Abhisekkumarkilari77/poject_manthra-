"""Split, label access, pass marks and intervals of the one-time 5G-NIDD test (configs/external_nidd/protocol.json)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.xids.data import PRIMITIVES
from src.xids.recovery.risk_fusion import Curve

SALT, LABELS_PER_RUN, FEWEST = 20261225, 500, 20


class Refused(RuntimeError):
    pass


def split(d: pd.DataFrame):
    """Row positions of the adaptation pool (3 tenths of groups) and the final test, and counts. No label is used."""
    pool = (pd.util.hash_array(d.group.to_numpy(np.uint64) ^ np.uint64(SALT)) % 10) < 3
    near = pd.util.hash_pandas_object(d[PRIMITIVES[1:]], index=False).to_numpy()  # everything but duration
    copy = ~pool & np.isin(near, near[pool])
    test = ~pool & ~copy
    audit = dict(rows=len(d), pool=int(pool.sum()), test=int(test.sum()), near_copies_removed=int(copy.sum()), shared_groups=len(set(d.group[pool]) & set(d.group[test])))
    return np.flatnonzero(pool), np.flatnonzero(test), audit


def sample(pool: np.ndarray, seed: int) -> np.ndarray:
    return np.sort(np.random.default_rng([seed, LABELS_PER_RUN, 41]).choice(pool, LABELS_PER_RUN, replace=False))


def decode(raw: pd.DataFrame, records: np.ndarray):
    """Labels of the asked source rows only: 0 for Benign, 1 for anything else."""
    taken = raw.iloc[records]
    if taken.Label.isna().any():
        raise ValueError("A requested record has no label")
    return (taken.Label.astype(str).str.strip().str.lower() != "benign").to_numpy(int), taken["Attack Type"].astype(str).to_numpy()


def digest(path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_lock(path, files) -> None:
    with Path(path).open("x", encoding="utf-8") as f:  # never overwritten
        json.dump({Path(p).as_posix(): digest(p) for p in files}, f, indent=1)


def check_lock(path) -> dict:
    if not Path(path).exists():
        raise Refused("There is no lock")
    locked = json.loads(Path(path).read_text(encoding="utf-8"))
    changed = [p for p, h in locked.items() if not Path(p).exists() or digest(p) != h]
    if changed:
        raise Refused(f"Changed after locking: {changed}")
    return locked


def passes_limits(r) -> bool:
    return r["recall"] >= .80 and r["fpr"] <= .05


def gate_g1(runs) -> str:
    if not all(r["valid"] for r in runs):
        return "INVALID"
    return "CONFIRMED" if all(passes_limits(r) and r["recall"] > r["zero_recall"] for r in runs) else "NOT_CONFIRMED"


def gate_g2(wins: int, runs: int, high: float) -> str:
    return "CONFIRMED" if runs == 12 and wins >= 9 and high < 0 else "NOT_CONFIRMED"


def gate_g8(runs) -> str:
    return "CONFIRMED" if all(passes_limits(r) and r["macro_f1"] > r["control_macro_f1"] for r in runs) else "NOT_CONFIRMED"


def both(statuses) -> str:
    """A gap is confirmed only if every test set confirms it."""
    if "INVALID" in statuses:
        return "INVALID"
    return "CONFIRMED" if all(s == "CONFIRMED" for s in statuses) else "NOT_CONFIRMED"


def group_weights(group: np.ndarray, n: int, seed: int = SALT):
    """Row weights of n bootstrap samples of whole groups."""
    index = np.unique(group, return_inverse=True)[1]
    size, rng = index.max() + 1, np.random.default_rng(seed)
    for _ in range(n):
        yield np.bincount(rng.integers(0, size, size), minlength=size)[index]


def aurc_interval(runs, group, n: int):
    """95% interval of the mean over runs of AURC(fused) - AURC(single). The runs share test rows, so they share samples."""
    curves = [(Curve(a, w), Curve(b, w)) for a, b, w in runs]
    gaps = [np.mean([a(w) - b(w) for a, b in curves]) for w in group_weights(group, n)]
    return np.quantile(gaps, [.025, .975])
