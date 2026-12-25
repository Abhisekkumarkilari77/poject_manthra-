"""Detectors for a new network, trained on a few labelled flows of it plus flows of the source network (G1)."""
from __future__ import annotations

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

METHODS = ("pooled", "target_only", "head", "weighted", "coral", "ensemble")


def coral(xs, xt):
    """Source features with the mean and covariance of the target (unlabelled)."""
    def root(c, power):
        v, w = np.linalg.eigh(c)
        return (w * np.maximum(v, 1e-6) ** power) @ w.T
    cov = lambda x: np.cov(x.T) + 1e-3 * np.eye(x.shape[1])
    return (xs - xs.mean(0)) @ root(cov(xs), -.5) @ root(cov(xt), .5) + xt.mean(0)


class FewLabel:
    """score(x) is an attack score. oof holds out-of-fold scores of the labelled flows, used to set the threshold."""

    def __init__(self, method: str, seed: int, prior=None):
        if method not in METHODS:
            raise ValueError(method)
        self.method, self.seed, self.prior = method, seed, prior

    def _design(self, x):
        return np.c_[x, self.prior(x)] if self.method == "head" else x

    def _fit(self, x, y):
        a, b, w = self._design(x), y, np.full(len(y), 5000 / len(y))
        if self.xs is not None:
            a, b, w = np.r_[a, self._design(self.xs)], np.r_[b, self.ys], np.r_[w, self.ws]
        kw = dict(min_samples_leaf=2, class_weight="balanced", n_jobs=1, random_state=self.seed)
        models = [RandomForestClassifier(200, **kw)]
        if self.method == "ensemble":
            models += [ExtraTreesClassifier(200, **kw), LGBMClassifier(n_estimators=100, num_leaves=15, min_child_samples=5, class_weight="balanced", n_jobs=1, verbose=-1, random_state=self.seed)]
        return [m.fit(a, b, sample_weight=w) for m in models]

    def _score(self, models, x):
        a = self._design(x)
        return np.mean([m.predict_proba(a)[:, 1] for m in models], axis=0)

    def fit(self, x, y, xs=None, ys=None, unlabelled=None):
        """x, y: labelled target flows. xs, ys: source flows. unlabelled: target flows without labels, for weighted and coral."""
        self.xs, self.ys, self.ws = (None, None, None) if self.method == "target_only" else (xs, ys, np.full(len(xs), .2))
        if self.method == "weighted":
            m = LogisticRegression(max_iter=500).fit(np.r_[xs, unlabelled], np.r_[np.zeros(len(xs)), np.ones(len(unlabelled))])
            ratio = np.exp(np.clip(m.decision_function(xs), -5, 5))
            self.ws = .2 * ratio / ratio.mean()
        elif self.method == "coral":
            self.xs = coral(xs, unlabelled)
        folds = StratifiedKFold(min(5, int(np.bincount(y, minlength=2).min())), shuffle=True, random_state=self.seed)
        self.oof = np.zeros(len(y))
        for a, b in folds.split(x, y):
            self.oof[b] = self._score(self._fit(x[a], y[a]), x[b])
        self.models = self._fit(x, y)
        return self

    def score(self, x):
        return self._score(self.models, x)
