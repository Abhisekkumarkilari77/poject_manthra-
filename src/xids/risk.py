"""Risk signals, their fusion (G2) and feasibility-aware abstention (G3). Fitted on source flows only."""
from __future__ import annotations

import numpy as np
from scipy.stats import beta
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import QuantileTransformer

from src.xids import data
from src.xids.features import features
from src.xids.models import Detector, JointNet

SIGNALS = ["uncertainty", "novelty", "disagreement"]


class RiskModel:
    """Three signals per flow, each expressed relative to ordinary source flows, and their weighted sum."""

    def __init__(self, detector, committee, reference, neighbours, seed):
        self.detector, self.committee = detector, committee
        self.scaler = QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=seed).fit(reference)
        self.neighbours = NearestNeighbors(n_neighbors=neighbours).fit(self._scale(reference))
        self.weights = np.ones(3) / 3

    def _scale(self, x):
        return np.clip(self.scaler.transform(x), -5, 5)

    def raw(self, x):
        p, t = self.detector.probability(x), self.detector.threshold
        side = np.where(p >= t, max(1 - t, 1e-9), max(t, 1e-9))
        novelty = self.neighbours.kneighbors(self._scale(x))[0].mean(1)
        others = np.mean([np.abs(d.probability(x) - p) for d in self.committee], axis=0)
        return np.column_stack([1 - np.abs(p - t) / side, novelty, others])

    def anchor(self, x):
        self.ordinary = np.sort(self.raw(x), axis=0)
        return self

    def signals(self, x):
        """Percentile among ordinary source flows, continuing above 1 for values never seen there."""
        raw, out = self.raw(x), []
        for v, o in zip(raw.T, self.ordinary.T):
            out.append(np.searchsorted(o, v, side="right") / len(o) + np.log1p(np.maximum(v / max(o[-1], 1e-9) - 1, 0)))
        return np.column_stack(out)

    def risk(self, signals):
        return signals @ self.weights

    def fast_risk(self, x):
        """Uncertainty alone, as a percentile among ordinary source flows (G6). No neighbour lookup, no committee."""
        p, t = self.detector.probability(x), self.detector.threshold
        side = np.where(p >= t, max(1 - t, 1e-9), max(t, 1e-9))
        v = 1 - np.abs(p - t) / side
        o = self.ordinary[:, 0]
        return np.searchsorted(o, v, side="right") / len(o) + np.log1p(np.maximum(v / max(o[-1], 1e-9) - 1, 0))

    def novel_share(self, signals, quantile):
        return float((signals[:, 1] > quantile).mean())


def fold_models(bundle, name, p, y, families, held, pv, yv, fv, cfg, seed):
    """Refit the detector and committee without the held-out attack families."""
    fit = ~held
    keep = ~np.isin(fv, np.unique(families[held & (y == 1)]))

    def refit(key):
        old = bundle[key].model
        if isinstance(old, JointNet):
            new = JointNet(cfg["proposed"], old.weights, seed).fit(p[fit], y[fit], data_folds(families[fit]))
        else:
            new = clone(old).fit(features(p[fit]), y[fit])
        return Detector(key, new).calibrate(features(pv[keep]), yv[keep], seed)

    return {key: refit(key) for key in {name, *cfg["baselines"]}}


def data_folds(family):
    """Three source environments, as in data.folds."""
    out, attack = np.empty(len(family), int), family != "Normal"
    names, counts = np.unique(family[attack], return_counts=True)
    order = {f: i % 3 for i, f in enumerate(names[np.argsort(-counts, kind="stable")])}
    out[attack] = [order[f] for f in family[attack]]
    out[~attack] = np.arange((~attack).sum()) * 3 // max(1, (~attack).sum())
    return out


def fit_fusion(signals, wrong):
    """Non-negative logistic weights that sum to one: a signal with a negative weight is removed."""
    use = list(range(signals.shape[1]))
    while use:
        c = LogisticRegression(class_weight="balanced", max_iter=1000).fit(signals[:, use], wrong).coef_[0]
        if (c >= 0).all() and c.sum() > 0:
            weights = np.zeros(signals.shape[1])
            weights[use] = c / c.sum()
            return weights
        use.pop(int(np.argmin(c)))
    return np.ones(signals.shape[1]) / signals.shape[1]


def aurc(risk, wrong, seed=0, weight=None):
    """Area under the risk-coverage curve: mean error rate when flows are accepted from low to high risk."""
    order = np.lexsort((np.random.default_rng(seed).random(len(risk)), risk))
    w = np.ones(len(risk)) if weight is None else weight[order].astype(float)
    covered = np.cumsum(w)
    ok = w > 0
    return float(((np.cumsum(w * wrong[order]) / np.maximum(covered, 1e-12))[ok] * w[ok]).sum() / w.sum())


def upper(k, n, confidence):
    return np.where(k >= n, 1.0, beta.ppf(confidence, k + 1, np.maximum(n - k, 1)))


def fit_policy(risk, y, h, cfg):
    """Largest accepted share whose miss and false alarm rates stay under the limits with confidence, or None."""
    order = np.argsort(risk, kind="stable")
    r, y, h = risk[order], y[order], h[order]
    attacks, normal = np.cumsum(y == 1), np.cumsum(y == 0)
    ok = (upper(np.cumsum((y == 1) & (h == 0)), attacks, cfg["confidence"]) <= cfg["maximum_miss_rate"]) & (
        upper(np.cumsum((y == 0) & (h == 1)), normal, cfg["confidence"]) <= cfg["maximum_false_alarm_rate"])
    ok &= np.r_[r[1:] != r[:-1], True] & (np.arange(1, len(r) + 1) >= cfg["minimum_coverage"] * len(r))
    return float(r[np.flatnonzero(ok)[-1]]) if ok.any() else None


def policy_rows(source, seed, n):
    """Fresh source flows from the validation groups, excluding the validation rows already used."""
    import pandas as pd
    group = pd.read_parquet(data.POOL / f"{source}.parquet", columns=["group"]).group.to_numpy(np.uint64)
    split = data.config()["split"]
    bucket = pd.util.hash_array(group ^ np.uint64(seed * 1000003)) % 10
    rows = np.flatnonzero((bucket >= split["train"]) & (bucket < split["train"] + split["validation"]))
    rows = np.setdiff1d(rows, data.partitions(source, seed)["validation"])
    return np.sort(np.random.default_rng([seed, 9]).choice(rows, n, replace=False))
