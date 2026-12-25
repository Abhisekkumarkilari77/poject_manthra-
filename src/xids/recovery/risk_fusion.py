"""Risk scores that also learn from labelled flows of the new network (G2). Higher score = decision more likely wrong."""
from __future__ import annotations

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.xids.risk import aurc, fit_fusion

FEW = 5  # with fewer wrong decisions among the labelled flows, the target cannot teach a risk score


def design(signals, margin):
    return np.c_[signals, margin, signals[:, 0] * signals[:, 2]]


def boosted(x, wrong, seed, weight=None, small=False):
    kw = dict(n_estimators=60, num_leaves=7, min_child_samples=10) if small else dict(n_estimators=150, num_leaves=15, min_child_samples=50)
    mono = [1, 1, 1, 0, 0] + [1] * (x.shape[1] - 5)
    m = LGBMClassifier(learning_rate=.05, monotone_constraints=mono, n_jobs=1, verbose=-1, random_state=seed, **kw).fit(x, wrong, sample_weight=weight)
    return lambda v: m.predict_proba(v)[:, 1]


def fit_scores(ds, ws, dt, wt, expert, seed):
    """All candidates. ds, ws: source design and errors; dt, wt: the same for the labelled target flows; expert: extra target signal."""
    base = boosted(ds, ws, seed)
    out = {"source_gbm": lambda d, e: base(d)}
    enough = FEW <= wt.sum() <= len(wt) - FEW
    x, y = np.r_[ds, dt], np.r_[ws, wt]
    weight = np.r_[np.ones(len(ws)), np.full(len(wt), len(ws) / len(wt))]
    repeat = np.r_[np.arange(len(ws)), len(ws) + np.repeat(np.arange(len(wt)), len(ws) // len(wt))]
    w = fit_fusion(x[repeat][:, :3], y[repeat])
    out["convex"] = lambda d, e: d[:, :3] @ w
    line = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(x, y, logisticregression__sample_weight=weight)
    out["logistic"] = lambda d, e: line.decision_function(d)
    both = boosted(x, y, seed, weight)
    out["gbm"] = lambda d, e: both(d)
    if enough:
        local = boosted(np.c_[dt, base(dt)], wt, seed, small=True)
        out["gbm_target"] = lambda d, e: local(np.c_[d, base(d)])
        joint = boosted(np.c_[dt, base(dt), expert], wt, seed, small=True)
        out["expert"] = lambda d, e: joint(np.c_[d, base(d), e])
    else:
        out["gbm_target"] = out["expert"] = out["source_gbm"]
    return out


def best_single(signals, wrong, fallback: int) -> int:
    """Signal with the lowest AURC on labelled flows. Without enough errors the source choice is kept."""
    return int(np.argmin([aurc(s, wrong) for s in signals.T])) if wrong.sum() >= FEW else fallback


class Curve:
    """AURC under many bootstrap weights with one sort. Equal to risk.aurc (tested)."""

    def __init__(self, risk, wrong):
        self.order = np.lexsort((np.random.default_rng(0).random(len(risk)), risk))
        self.wrong = wrong[self.order]

    def __call__(self, weight):
        w = weight[self.order].astype(float)
        return float((np.cumsum(w * self.wrong) / np.maximum(np.cumsum(w), 1e-12) * w).sum() / w.sum())


def compare(fused, single, wrong, n, seed):
    """95% bootstrap interval of AURC(fused) - AURC(single). A win needs an upper end below zero; a tie is no win."""
    rng, a, b, size = np.random.default_rng(seed), Curve(fused, wrong), Curve(single, wrong), len(wrong)
    gaps = [a(w) - b(w) for w in (np.bincount(rng.integers(0, size, size), minlength=size) for _ in range(n))]
    return np.quantile(gaps, [.025, .975])
