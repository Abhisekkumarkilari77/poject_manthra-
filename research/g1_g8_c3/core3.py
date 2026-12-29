"""Methods of campaign c3: richer inputs, two source networks, 500 target labels (docs/G1_G8_PLAN_C3.md)."""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "research/g1_g8_c2"))
from core import c1, engine, rates  # noqa: E402,F401  (campaigns c1 and c2, not changed)

OUT = ROOT / "results/g1g8_v2/c3"
NETWORKS, METHODS, OLD = ("cic", "unsw", "hikari"), ("R1", "R2"), list(range(13))
RATE, CAUTIOUS, TREES = 0.04, 0.2, 200


@lru_cache(None)
def table(name):
    return {f.stem.split("_", 1)[1]: np.load(f, mmap_mode="r") for f in (OUT / "data").glob(f"{name}_*.npy")}


def width():
    return 13 + len(json.loads((OUT / "agreement.json").read_text())["kept"])


def rng_for(seed, name, step):
    return np.random.default_rng([seed, NETWORKS.index(name), step])


def source_sample(name, seed):
    """Row numbers (train, validation): 2,500 + 2,500 and 1,250 + 1,250, disjoint."""
    y, rng = np.asarray(table(name)["y"]), rng_for(seed, name, 81)
    parts = [rng.permutation(np.flatnonzero(y == c))[:3750] for c in (0, 1)]
    assert min(map(len, parts)) == 3750
    return np.concatenate([p[:2500] for p in parts]), np.concatenate([p[2500:] for p in parts])


def strange(own, columns, seed):
    """Score for 'unlike this network's usual traffic', from its own unlabelled flows."""
    model = IsolationForest(n_estimators=100, random_state=seed, n_jobs=1).fit(own[:, columns])
    return lambda x: -model.score_samples(x[:, columns])


def draw(x, rng, n=5000):
    return np.asarray(x[np.sort(rng.choice(len(x), min(n, len(x)), replace=False))])


def view(x, columns, score=None):
    x = np.asarray(x)
    return np.c_[x[:, columns], score(x)] if score else x[:, columns]


def sources(target, seed, columns, novelty):
    """((x, y), (validation x, y)) of all networks but the target, as the detector sees them."""
    train, valid = [], []
    for name in NETWORKS:
        if name != target:
            t = table(name)
            score = strange(draw(t["x"], rng_for(seed, name, 82)), columns, seed) if novelty else None
            for rows, out in zip(source_sample(name, seed), (train, valid)):
                out.append((view(t["x"][rows], columns, score), np.asarray(t["y"][rows]).astype(int)))
    join = lambda parts: tuple(np.concatenate(v) for v in zip(*parts))
    return join(train), join(valid)


def fit(x, y, source, seed, jobs=2):
    """As engine.fit_pooled: the labelled target flows together weigh five times the source flows together."""
    xs, ys = source
    w = np.r_[np.full(len(x), len(xs) / len(x)), np.full(len(xs), 0.2)] if len(xs) and len(x) else None
    return engine.forest(np.r_[x, xs], np.r_[y, ys], w, TREES, seed, jobs)


def alarm_score(model, x):
    return engine.alarm_score(model, x) if 1 in model.classes_ else np.zeros(len(x))


def fit_zero(source, valid, seed, jobs=2):
    model = fit(source[0][:0], source[1][:0], source, seed, jobs)
    return model, float(np.quantile(alarm_score(model, valid[0][valid[1] == 0]), 1 - RATE)) + 1e-9


def fit_labelled(x, y, source, seed, jobs=2):
    """(model, cautious threshold from out-of-fold normal flows), or None when the labels cannot support one."""
    if (y == 0).sum() < 20 or ((y == 1).sum() == 0 and not len(source[1])):
        return None
    folds = (StratifiedKFold if np.bincount(y, minlength=2).min() >= 5 else KFold)(5, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    for a, b in folds.split(x, y):
        oof[b] = alarm_score(fit(x[a], y[a], source, seed, jobs), x[b])
    cut = engine.cautious_cut(oof[y == 0], CAUTIOUS)
    return None if cut is None else (fit(x, y, source, seed, jobs), cut)


# G8 ---------------------------------------------------------------------------------------------------------------
def directions(target, seed):
    """AUC - 0.5 of every input in every source network, on 20,000 random flows."""
    rows = []
    for name in NETWORKS:
        if name != target:
            t = table(name)
            i = np.sort(rng_for(seed, name, 83).choice(len(t["y"]), 20000, replace=False))
            x, y = np.asarray(t["x"][i]), np.asarray(t["y"][i])
            rows.append([roc_auc_score(y, x[:, j]) - 0.5 for j in range(x.shape[1])])
    return np.array(rows)


def consistent(d, margin=0.05, fewest=5):
    same = (d > 0).all(0) | (d < 0).all(0)
    weakest = np.abs(d).min(0)
    keep = np.flatnonzero(same & (weakest >= margin))
    if len(keep) < fewest:
        keep = np.lexsort((-weakest, ~same))[:fewest]
    return sorted(int(k) for k in keep)
