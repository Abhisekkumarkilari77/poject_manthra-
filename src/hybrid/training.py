"""All optimization happens here, without target test data."""
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold
from sklearn.covariance import LedoitWolf
from src.defense.soft_consistency import SoftConsistencyEstimator
from src.features.scale_free_features import representation
from . import adaptation
from .models import Branches, fusion_models, fuse, probability, operating_points, CAPS


def transform(model, x, target=False):
    return representation(x) if model is None else model.transform(x, target)


def fit_branches(train, cal, options, unlabeled, config):
    raw, y, g = train
    xc, yc = cal
    model = None
    if unlabeled is not None:
        model = adaptation.fit(raw, y, unlabeled, config)
    x = transform(model, raw)
    branch = Branches().fit(
        x, y, g, raw[:, 3], transform(model, xc), yc, xc[:, 3], *options
    )
    return model, branch


def signals(x, z, support, consistency):
    p = np.clip(z[:, 0], 1e-9, 1 - 1e-9)
    entropy = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    dist = np.sqrt(np.maximum(0, support.mahalanobis(x)))
    return np.column_stack(
        (entropy, dist / (1 + dist), consistency.score(x), abs(z[:, 0] - z[:, 1]))
    )


@dataclass
class Frozen:
    adaptation: object
    branch: Branches
    methods: tuple
    fusion: dict
    choices: dict
    support: object
    consistency: object
    background: np.ndarray

    def predict(self, raw, target=True):
        x = transform(self.adaptation, raw, target)
        z = self.branch.predict(x, raw[:, 3], self.methods)
        return z, signals(x, z, self.support, self.consistency)

    def score(self, z, kind):
        return fuse(z, kind, self.fusion[kind])


def train_models(train, cal, val, options, unlabeled=None, config=None):
    raw, y, g = train
    xv, yv = val
    model, branch = fit_branches(train, cal, options, unlabeled, config)
    v = transform(model, xv)
    methods = []
    calibration = []
    for j, r in enumerate(branch.raw(v, xv[:, 3])):
        scores = {}
        for name, m in branch.calibrators[j].items():
            p = probability(m, r)
            scores[name] = log_loss(yv, p, labels=[0, 1])
            calibration.append(
                dict(
                    branch=j,
                    method=name,
                    log_loss=scores[name],
                    brier=np.mean((p - yv) ** 2),
                    ece=abs(
                        np.bincount(np.minimum(9, (10 * p).astype(int)), weights=p - yv)
                    ).sum()
                    / len(p),
                )
            )
        methods.append(min(scores, key=scores.get))
    z = branch.predict(v, xv[:, 3], methods)
    oof = np.empty((len(y), 4))
    risks = np.empty_like(oof)
    cv = GroupKFold(min(3, len(np.unique(g))))
    for tr, te in cv.split(raw, y, g):
        fm, fb = fit_branches((raw[tr], y[tr], g[tr]), cal, options, unlabeled, config)
        x = transform(fm, raw[tr])
        held = transform(fm, raw[te])
        oof[te] = fb.predict(held, raw[te, 3], methods)
        risks[te] = signals(
            held, oof[te], LedoitWolf().fit(x), SoftConsistencyEstimator().fit(x)
        )
    fusion = fusion_models(oof, y, g, options[-1])
    x = transform(model, raw)
    frozen = Frozen(
        model,
        branch,
        methods,
        fusion,
        {},
        LedoitWolf().fit(x),
        SoftConsistencyEstimator().fit(x),
        raw[adaptation.subset(len(y), 16, options[-1])],
    )
    results = []
    for name, m in fusion.items():
        p = fuse(z, name, m)
        for row in operating_points(yv, p):
            results.append(dict(row, fusion=name, brier=np.mean((yv - p) ** 2)))
    for protocol in ["U", "combined"] if model else ["S"]:
        for cap in CAPS:
            # U is supervised only. The two hybrid arms require both branches.
            candidates = [
                r
                for r in results
                if r["cap"] == cap
                and (
                    r["fusion"] == "SH01"
                    if protocol == "U"
                    else r["fusion"] not in ("SH01", "SH02")
                )
            ]
            best = max(
                candidates,
                key=lambda r: (
                    r["feasible"],
                    r["ba"] or 0,
                    r["max_recall"],
                    -r["brier"],
                ),
            )
            frozen.choices[protocol, cap] = best
    return (
        frozen,
        results,
        calibration,
        (oof, risks),
        (z, signals(v, z, frozen.support, frozen.consistency)),
    )
