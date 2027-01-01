"""The six networks in one shape, and the source rows drawn from them.

`minute` is the minute in which a flow ENDED (context_g1_g8/code/tables.py). A flow is scored when it ends, so the stream is
in that order. `fake=True` makes labels up and reads no label file.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from paths import ROOT, SETTINGS, load as load_file

TIMED = ("cic", "unsw", "nidd", "iot23", "toniot")
NETWORKS = TIMED + ("hikari",)
CONTEXT = ROOT / "context_g1_g8/data"
C2 = ROOT / "results/g1g8_v2/c2/data"


@dataclass
class Net:
    name: str
    p: np.ndarray            # duration, forward and backward packets, forward and backward bytes, is UDP
    counts: np.ndarray       # the 12 traffic-history counts, or None
    y: np.ndarray
    family: np.ndarray       # "-" for a normal flow
    group: np.ndarray        # identical flows share it
    sender: np.ndarray       # or None
    minute: np.ndarray       # or None
    row: np.ndarray


@dataclass
class Source:
    x: np.ndarray
    p: np.ndarray
    counts: np.ndarray
    y: np.ndarray
    check_x: np.ndarray      # other normal flows, for the threshold when there are no target labels
    rows: np.ndarray
    check_rows: np.ndarray


def join(y, family, p_theirs, rows, p_ours):
    """Labels in the order of our table. With `rows`, the label file has more flows and its primitives must match ours."""
    if rows is not None:
        if not np.array_equal(p_theirs[rows], p_ours):
            raise ValueError("the label file does not match the table")
        y, family = y[rows], family[rows]
    y = np.asarray(y).astype(int)
    if len(y) != len(p_ours) or not np.isin(y, (0, 1)).all():
        raise ValueError("a sealed or unknown label reached the study")
    return y, np.where(y == 1, np.asarray(family).astype(str), "-")


def _labels(name, row, p):
    if name in ("cic", "unsw"):
        from src.xids import final
        assert not final.is_holdout(name)[row].any(), "sealed flows in the table"
        family = pd.read_parquet(ROOT / f"results/xids/data/{name}_family.parquet").family.to_numpy()[row]
        return join(final.dev_labels(name)[row], family, None, None, p)
    path = CONTEXT / "iot23_y.npz" if name == "iot23" else C2 / f"{name}.npz"
    with np.load(path) as z:
        if name in ("nidd", "toniot"):
            return join(z["y"], z["family"], z["p"], row, p)
        return join(z["y"], z["family"], None, None, p)


def load(name, fake=False):
    if name == "hikari":  # no start times and no hosts, so no counts
        with np.load(C2 / "hikari.npz") as z:
            p, group = z["p"], z["group"]
        t = dict(counts=None, sender=None, minute=None, row=np.arange(len(p)))
    else:
        with np.load(CONTEXT / f"{name}.npz") as z:
            p, group = z["p"], z["group"]
            t = dict(counts=z["plain"], sender=z["sender"], minute=z["minute"], row=z["row"])
    if not fake:
        y, family = _labels(name, t["row"], p)
    order = slice(None) if t["minute"] is None else np.lexsort((t["row"], t["minute"]))
    t = {k: v if v is None else v[order] for k, v in t.items()}
    p, group = p[order], group[order]
    if fake:
        y = (np.random.default_rng(len(group)).random(len(group)) < 0.3).astype(int)
        family = np.where(y == 1, "made_up", "-")
    else:
        y, family = y[order], family[order]
    return Net(name=name, p=p, y=y, family=family, group=group, **t)


def inputs(net, rows=None):
    """The 13 flow inputs, then the 12 counts when the network has them."""
    from src.xids.features import features
    rows = slice(None) if rows is None else rows
    x = features(net.p[rows])
    if net.counts is not None:
        x = np.c_[x, net.counts[rows]]
    return x.astype(np.float32)


def source_rows(net, seed):
    """Half normal, half attack, chosen at random, and further normal flows."""
    n, m = SETTINGS["source_per_class"], SETTINGS["source_check_normals"]
    rng = np.random.default_rng([seed, 11])
    normal, attack = (rng.permutation(np.flatnonzero(net.y == c)) for c in (0, 1))
    if len(normal) < n + m or len(attack) < n:
        raise ValueError(f"{net.name}: too few flows of one class")
    rows, check = np.r_[normal[:n], attack[:n]], normal[n:n + m]
    counts = None if net.counts is None else net.counts[rows]
    return Source(inputs(net, rows), net.p[rows], counts, net.y[rows], inputs(net, check), rows, check)
