"""Methods of campaign c2: five source networks, 500 target labels, features that keep their direction."""
from __future__ import annotations

import importlib.util
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]


def _load(name, path):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


c1 = _load("g1g8_c1_run", ROOT / "research/g1_g8_v2/run.py")  # campaign c1, not changed
engine = c1.engine
from src.xids.features import features  # noqa: E402

EXTERNAL = ("nidd", "iot23", "toniot", "hikari")
NETWORKS = ("cic", "unsw", *EXTERNAL)
METHODS = ("M1", "M2", "M3")
DATA = ROOT / "results/g1g8_v2/c2/data"
RATE, CAUTIOUS, TREES = 0.04, 0.2, 200


def share(name):
    """Writes the arrays of one network once as .npy files, so that all workers map the same copy."""
    folder = DATA / "shared"
    if (folder / f"{name}_y.npy").exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    if name in EXTERNAL:
        z = np.load(DATA / f"{name}.npz")
        x, y, group = features(z["p"]), z["y"].astype(int), z["group"]
    else:
        x, y, group = (c1.table(name)[k] for k in ("x", "y", "group"))
    for key, value in dict(x=x, group=group, y=y).items():  # y last: it marks a complete set
        np.save(folder / f"{name}_{key}.npy", value)


@lru_cache(None)
def shared(name):
    return {k: np.load(DATA / "shared" / f"{name}_{k}.npy", mmap_mode="r") for k in ("x", "y", "group")}


external = shared


def sources_for(target, leave_out=()):
    return [n for n in NETWORKS if n != target and n not in leave_out]


def source_pool(name, seed):
    """Features and labels a source network may give. CIC and UNSW: open flow groups only (holdout rows are dropped by c1.table)."""
    return shared(name)["x"], shared(name)["y"]


def source_sample(name, seed):
    """(train x, y), (validation x, y): balanced and disjoint."""
    x, y = source_pool(name, seed)
    rng = np.random.default_rng([seed, NETWORKS.index(name), 71])
    parts = [rng.permutation(np.flatnonzero(y == c))[:3750] for c in (0, 1)]
    if min(map(len, parts)) < 3750:
        raise ValueError(f"{name}: too few flows of one class")
    train, valid = np.concatenate([p[:2500] for p in parts]), np.concatenate([p[2500:] for p in parts])
    return (x[train], y[train]), (x[valid], y[valid])


# Scaling: no label is used ----------------------------------------------------------------------------------------
def reference(x):
    q = np.quantile(np.asarray(x[:, :11]), [0.25, 0.5, 0.75], axis=0)
    return q[1], np.maximum(q[2] - q[0], 1e-3)


def scaled(x, ref):
    out = x.copy()
    out[:, :11] = np.clip((x[:, :11] - ref[0]) / ref[1], -10, 10)
    return out


def natural(name, seed):
    """Unlabelled flows as they come, for the scaling of a source network."""
    x, _ = source_pool(name, seed)
    return x[np.random.default_rng([seed, NETWORKS.index(name), 72]).choice(len(x), min(len(x), 20000), replace=False)]


def pooled_source(target, seed, scale, leave_out=()):
    train, valid = [], []
    for name in sources_for(target, leave_out):
        (a, ya), (b, yb) = source_sample(name, seed)
        if scale:
            ref = reference(natural(name, seed))
            a, b = scaled(a, ref), scaled(b, ref)
        train.append((a, ya))
        valid.append((b, yb))
    join = lambda parts: tuple(np.concatenate(v) for v in zip(*parts))
    return join(train), join(valid)


# Detector ---------------------------------------------------------------------------------------------------------
class Detector:
    """Random forest on source and labelled target flows, with an optional score for 'unlike normal traffic'."""

    def __init__(self, columns, novelty, seed, jobs=2):
        self.columns, self.novelty, self.seed, self.jobs = list(columns), novelty, seed, jobs

    def _view(self, x):
        v = x[:, self.columns]
        return np.c_[v, -self.normal.score_samples(v)] if self.novelty else v

    def fit(self, x, y, xs, ys):
        """x, y: labelled target flows (may be empty). xs, ys: source flows (may be empty)."""
        if self.novelty:
            rng = np.random.default_rng([self.seed, 73])
            draw = [v[rng.choice(len(v), 2000, replace=len(v) < 2000)] for v in (x[y == 0], xs[ys == 0]) if len(v)]
            self.normal = IsolationForest(n_estimators=100, random_state=self.seed, n_jobs=1).fit(np.concatenate(draw)[:, self.columns])
        if len(xs) and len(x):
            w = np.r_[np.full(len(x), len(xs) / len(x)), np.full(len(xs), 0.2)]  # as engine.fit_pooled
        else:
            w = None
        self.model = engine.forest(self._view(np.r_[x, xs]), np.r_[y, ys], w, TREES, self.seed, self.jobs)
        return self

    def score(self, x):
        return engine.alarm_score(self.model, self._view(x)) if 1 in self.model.classes_ else np.zeros(len(x))


def fit_zero(source, valid, columns, novelty, seed, jobs=2):
    none = source[0][:0], source[1][:0]
    d = Detector(columns, novelty, seed, jobs).fit(*none, *source)
    return d, float(np.quantile(d.score(valid[0][valid[1] == 0]), 1 - RATE)) + 1e-9


def fit_labelled(x, y, source, columns, novelty, seed, jobs=2):
    """(detector, cautious threshold from out-of-fold normal flows) or None when the labels cannot support one."""
    if (y == 0).sum() < 20 or ((y == 1).sum() == 0 and not len(source[1])):
        return None
    folds = (StratifiedKFold if np.bincount(y, minlength=2).min() >= 5 else KFold)(5, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    for a, b in folds.split(x, y):
        oof[b] = Detector(columns, novelty, seed, jobs).fit(x[a], y[a], *source).score(x[b])
    cut = engine.cautious_cut(oof[y == 0], CAUTIOUS)
    return None if cut is None else (Detector(columns, novelty, seed, jobs).fit(x, y, *source), cut)


# G8: features that keep their direction ---------------------------------------------------------------------------
def directions(target, seed, leave_out=()):
    rows = []
    for name in sources_for(target, leave_out):
        x, y = source_pool(name, seed)
        i = np.random.default_rng([seed, NETWORKS.index(name), 74]).choice(len(x), min(len(x), 20000), replace=False)
        rows.append([roc_auc_score(y[i], x[i, j]) - 0.5 for j in range(x.shape[1])])
    return np.array(rows)


def consistent(d, fewest=3):
    """Columns with the same sign in all but at most one network; else the `fewest` most consistent ones."""
    agree = np.maximum((d > 0).sum(0), (d < 0).sum(0))
    keep = np.flatnonzero(agree >= len(d) - 1)
    if len(keep) < fewest:
        keep = np.lexsort((-np.abs(d.mean(0)), -agree))[:fewest]
    return sorted(int(k) for k in keep)


def rates(counts):
    tp, fp, tn, fn = counts
    return dict(recall=tp / max(tp + fn, 1), fpr=fp / max(fp + tn, 1), macro_f1=float(engine.macro_f1(tp, fp, tn, fn)))
