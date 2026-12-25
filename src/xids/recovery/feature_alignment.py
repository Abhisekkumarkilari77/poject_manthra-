"""Feature choice with a few target labels, and alignment without labels (G8)."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import QuantileTransformer


def direction(x, y):
    """AUC - 0.5 of every feature: the sign says whether high values mean attack."""
    return np.array([roc_auc_score(y, c) - .5 for c in x.T])


def agreement(xs, ys, x, y, minimum=.1):
    a, c = direction(xs, ys), direction(x, y)
    both = np.where(np.sign(a) == np.sign(c), np.minimum(np.abs(a), np.abs(c)), 0)
    return np.flatnonzero(both >= minimum) if (both >= minimum).any() else np.array([int(np.argmax(both))])


def stable(xs, ys, x, y, seed, times=50, share=.8):
    """Features that the agreement rule keeps in most bootstrap samples of the labelled flows."""
    rng, count = np.random.default_rng(seed), np.zeros(x.shape[1])
    one, zero = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    for _ in range(times):
        i = np.r_[rng.choice(one, len(one)), rng.choice(zero, len(zero))]
        count[agreement(xs, ys, x[i], y[i])] += 1
    return np.flatnonzero(count >= share * times) if (count >= share * times).any() else np.array([int(np.argmax(count))])


def forward(xs, ys, x, y, seed, most=6):
    """Add the feature that most improves the AUC of a source-trained forest on the labelled target flows."""
    i = np.random.default_rng(seed).choice(len(ys), 4000, replace=False)
    auc = lambda c: roc_auc_score(y, RandomForestClassifier(30, min_samples_leaf=5, class_weight="balanced", n_jobs=1, random_state=seed).fit(xs[i][:, c], ys[i]).predict_proba(x[:, c])[:, 1])
    keep, best = [], 0.0
    while len(keep) < most:
        v, j = max((auc(keep + [j]), -j) for j in range(x.shape[1]) if j not in keep)
        if v <= best + .005:
            break
        keep, best = keep + [-j], v
    return np.sort(np.array(keep))


SELECTORS = dict(agreement=lambda xs, ys, x, y, seed: agreement(xs, ys, x, y), stable=stable, forward=forward)


def aligner(unlabelled, seed):
    """Every feature becomes its rank within its own network."""
    return QuantileTransformer(n_quantiles=200, output_distribution="uniform", random_state=seed).fit(unlabelled).transform
