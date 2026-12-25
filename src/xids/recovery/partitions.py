"""Fixed split of the open groups into adapt, inner and outer."""
from __future__ import annotations

import numpy as np
import pandas as pd
import yaml

from src.xids import data
from src.xids.final import dev_labels, groups, is_holdout, rows

CFG = yaml.safe_load((data.ROOT / "configs/xids_recovery_v1.yaml").read_text(encoding="utf-8"))
PARTS = ("outer", "inner", "adapt")
_mask: dict = {}


def mask(name: str, part: str) -> np.ndarray:
    if (name, part) not in _mask:
        c = CFG["cohorts"]
        bucket = pd.util.hash_array(groups(name) ^ np.uint64(c["salt"])) % 10
        start = sum(c[p] for p in PARTS[:PARTS.index(part)])
        _mask[name, part] = ~is_holdout(name) & (bucket >= start) & (bucket < start + c[part])
    return _mask[name, part]


def draw(name: str, part: str, seed: int, n: int, tag: int, skip=()) -> np.ndarray:
    """Random rows of one part, without any group that occurs in `skip`."""
    ok = np.flatnonzero(mask(name, part))
    if len(skip):
        g = groups(name)
        ok = ok[~np.isin(g[ok], np.unique(g[skip]))]
    return np.sort(np.random.default_rng([seed, tag]).choice(ok, min(n, len(ok)), replace=False))


def source_rows(name: str, seed: int) -> np.ndarray:
    """Rows the locked source models of this seed were fitted or calibrated on."""
    r = rows(name, seed)
    return np.r_[r["train"], r["validation"], r["dev"]]


def eval_rows(name: str, part: str, seed: int) -> np.ndarray:
    return draw(name, part, seed, CFG["eval_rows"], 101 if part == "inner" else 102, source_rows(name, seed))


def label_rows(name: str, seed: int, n: int, attacks, number: int) -> tuple[np.ndarray, np.ndarray]:
    """Exactly n labelled flows from adapt. attacks = a fixed number, or "random" to label flows as they come."""
    pool = draw(name, "adapt", seed, 200000, 103, source_rows(name, seed))
    y, rng = dev_labels(name), np.random.default_rng([seed, n, 0 if attacks == "random" else int(attacks), number, 13])
    if attacks == "random":
        pick = rng.choice(pool, n, replace=False)
    else:
        pick = np.r_[rng.choice(pool[y[pool] == 1], attacks, replace=False), rng.choice(pool[y[pool] == 0], n - attacks, replace=False)]
    if (y[pick] < 0).any():
        raise ValueError("A holdout label was requested")
    return pick, y[pick]
