"""Time-ordered replay with a label broker, and exact gate checks."""
from __future__ import annotations

from fractions import Fraction

import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold, StratifiedKFold


class Broker:
    """Keeps the target labels. Releases only annotation-lane, completed flows, within budget, after a delay."""

    def __init__(self, labels, lane, available, budget, delay):
        self._labels, self._lane, self._available = labels, lane, available
        self.budget, self.delay = budget, delay
        self._queried, self._release, self.log = [], [], []

    def request(self, ids, now):
        ids = np.asarray(ids, dtype=np.int64)
        if len(ids) == 0:
            return
        reason = ("evaluation flow" if not self._lane[ids].all() else
                  "not completed" if (self._available[ids] > now).any() else
                  "asked twice" if np.isin(ids, self._queried).any() or len(np.unique(ids)) != len(ids) else
                  "over budget" if len(self._queried) + len(ids) > self.budget else None)
        self.log.append({"at": float(now), "n": len(ids), "refused": reason})
        if reason:
            raise PermissionError(reason)
        self._queried += ids.tolist()
        self._release += [now + self.delay] * len(ids)

    def released(self, now):
        ids = np.array([i for i, t in zip(self._queried, self._release) if t <= now], dtype=np.int64)
        return ids, self._labels[ids]

    @property
    def queried(self):
        return np.array(self._queried, dtype=np.int64)


def blocks(start, warmup, size):
    """Index bounds of evaluation blocks in a time-sorted stream. A block never splits one timestamp."""
    edges, at = [], warmup
    while at < len(start):
        while at < len(start) and start[at] == start[at - 1]:
            at += 1
        if at < len(start):
            edges.append(at)
        at += size
    edges.append(len(start))
    return list(zip(edges[:-1], edges[1:]))


def cautious_cut(normal, alpha):
    """Lowest threshold whose one-sided upper bound on the false-alarm rate is at most 0.05, or None."""
    s = np.sort(normal)[::-1]
    n, best = len(s), None
    for k in range(n):
        if beta.ppf(1 - alpha, k + 1, n - k) > 0.05:
            break
        best = s[k]
    return None if best is None else float(best) + 1e-9


def forest(x, y, weight, trees, seed, jobs):
    return RandomForestClassifier(trees, min_samples_leaf=2, class_weight="balanced", n_jobs=jobs,
                                  random_state=seed).fit(x, y, sample_weight=weight)


def alarm_score(model, x):
    return model.predict_proba(x)[:, list(model.classes_).index(1)]


def fit_pooled(x, y, xs, ys, seed, trees, rate, jobs=2, cautious=None):
    """Registered recipe: labelled target flows plus source rows; threshold from out-of-fold target normals.

    Returns (model, threshold) or None when the labels cannot support a threshold.
    """
    def fit(i):
        a = np.r_[x[i], xs]
        b = np.r_[y[i], ys]
        w = np.r_[np.full(len(i), len(xs) / len(i)), np.full(len(xs), 0.2)]
        return forest(a, b, w, trees, seed, jobs)

    if (y == 0).sum() < 20:
        return None
    counts = np.bincount(y, minlength=2)
    folds = (StratifiedKFold if counts.min() >= 5 else KFold)(5, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    for a, b in folds.split(x, y):
        oof[b] = alarm_score(fit(a), x[b])
    normal = oof[y == 0]
    cut = cautious_cut(normal, cautious) if cautious else float(np.quantile(normal, 1 - rate)) + 1e-9
    return None if cut is None else (fit(np.arange(len(y))), cut)


def confusion(y, alarm):
    return (int((alarm & (y == 1)).sum()), int((alarm & (y == 0)).sum()),
            int((~alarm & (y == 0)).sum()), int((~alarm & (y == 1)).sum()))  # tp, fp, tn, fn


def g1_passes(tp, fp, tn, fn):
    """recall >= 0.80 and false-alarm rate <= 0.05, in whole numbers. None when a class is absent."""
    positive, negative = tp + fn, fp + tn
    if positive == 0 or negative == 0:
        return None
    return 5 * tp >= 4 * positive and 20 * fp <= negative


def macro_f1(tp, fp, tn, fn) -> Fraction:
    attack = Fraction(2 * tp, 2 * tp + fp + fn) if tp + fp + fn else Fraction(0)
    normal = Fraction(2 * tn, 2 * tn + fn + fp) if tn + fn + fp else Fraction(0)
    return (attack + normal) / 2


def gain_interval(subset_blocks, full_blocks, replicates, seed):
    """95% interval of macro-F1(subset) - macro-F1(full), resampling whole time blocks (same draw for both)."""
    a, b = np.asarray(subset_blocks, dtype=float), np.asarray(full_blocks, dtype=float)
    draw = np.random.default_rng(seed).integers(0, len(a), (replicates, len(a)))

    def f1(c):
        tp, fp, tn, fn = c[..., 0], c[..., 1], c[..., 2], c[..., 3]
        return (tp / np.maximum(2 * tp + fp + fn, 1) + tn / np.maximum(2 * tn + fn + fp, 1))

    diff = f1(a[draw].sum(axis=1)) - f1(b[draw].sum(axis=1))
    return float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))


def relative(x, source, history, settings):
    """Scale columns 0..10 by a median and spread shrunk from source towards target history. Flags stay."""
    m, r = source
    if len(history):
        w = len(history) / (len(history) + settings["kappa"])
        sample = history[np.linspace(0, len(history) - 1, min(len(history), 20000)).astype(int)]
        q = np.quantile(sample[:, :11], [0.25, 0.5, 0.75], axis=0)
        m, r = (1 - w) * m + w * q[1], (1 - w) * r + w * (q[2] - q[0])
    out = x.copy()
    out[:, :11] = np.clip((x[:, :11] - m) / np.maximum(r, settings["epsilon"]), -settings["clip"], settings["clip"])
    return out


def source_reference(x):
    q = np.quantile(x[:, :11], [0.25, 0.5, 0.75], axis=0)
    return q[1], q[2] - q[0]


def day_text(seconds):
    return str(pd.to_datetime(seconds, unit="s"))
