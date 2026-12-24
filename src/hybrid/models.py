"""Source-only screening, group cross-fitting, calibration and fusion."""
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    IsolationForest,
)
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import OneClassSVM

from src.features.scale_free_features import representation
from .adaptation import subset

CAPS = (0.05, 0.10)


def operating_points(y, p):
    """One sort for both caps. Only evaluate ends of tied probability blocks."""
    if not np.isfinite(p).all() or set(np.unique(y)) != {0, 1}:
        raise ValueError("Finite scores and both classes required")
    order = np.argsort(-p, kind="stable")
    v = p[order]
    end = np.flatnonzero(np.r_[v[:-1] != v[1:], True])
    tp = np.cumsum(y[order])[end]
    recall = tp / y.sum()
    fpr = (1 + end - tp) / (len(y) - y.sum())
    ba = (1 + recall - fpr) / 2
    for cap in CAPS:
        allowed = fpr <= cap
        good = np.flatnonzero(allowed & (recall >= 0.65))
        row = dict(
            cap=cap,
            feasible=bool(len(good)),
            max_recall=recall[allowed].max(initial=0),
            threshold=None,
            ba=None,
        )
        if len(good):
            i = good[np.argmax(ba[good])]
            row.update(threshold=v[end[i]], ba=ba[i], recall=recall[i], fpr=fpr[i])
        yield row


def weights(y, g):
    _, i, n = np.unique(g, return_inverse=True, return_counts=True)
    w = 1 / np.sqrt(n[i])
    return w * len(y) / (2 * np.bincount(y, weights=w)[y])


def supervised(kind, seed):
    if kind == "LR":
        return LogisticRegression(max_iter=300)
    if kind == "ET":
        return ExtraTreesClassifier(
            n_estimators=40, max_depth=12, min_samples_leaf=6, random_state=seed
        )
    if kind == "HGB":
        return HistGradientBoostingClassifier(
            max_iter=55,
            max_leaf_nodes=15,
            l2_regularization=1,
            early_stopping=False,
            random_state=seed,
        )
    raise ValueError(kind)


def anchor_fit(kind, x, p, seed):
    """Call only on benign training rows."""
    if kind == "B01":
        return IsolationForest(n_estimators=48, random_state=seed).fit(x)
    if kind == "B02":
        return LedoitWolf().fit(x)
    if kind == "B03":
        return LocalOutlierFactor(novelty=True, n_neighbors=min(20, len(x) - 1)).fit(x)
    if kind == "B04":
        return OneClassSVM(nu=0.05).fit(x)
    if kind == "B05":
        return MLPRegressor(
            hidden_layer_sizes=(6, 3, 6),
            max_iter=250,
            random_state=seed,
            early_stopping=True,
        ).fit(x, x)
    if kind == "B06":
        return GaussianMixture(3, reg_covar=1e-4, random_state=seed).fit(x)
    if kind == "B07":
        return (anchor_fit("B01", x, p, seed), anchor_fit("B02", x, p, seed))
    if kind == "B08":
        models = {-1: LedoitWolf().fit(x)}
        for code in np.unique(p):
            if (p == code).sum() >= 64:
                models[code] = LedoitWolf().fit(x[p == code])
        return models
    raise ValueError(kind)


def anomaly(model, x, p):
    if isinstance(model, dict):
        out = np.empty(len(x))
        for k in np.unique(p):
            out[p == k] = anomaly(model.get(k, model[-1]), x[p == k], p[p == k])
        return out
    if isinstance(model, tuple):
        return anomaly(model[0], x, p) + 0.1 * np.log1p(anomaly(model[1], x, p))
    if isinstance(model, LedoitWolf):
        return np.sqrt(np.maximum(0, model.mahalanobis(x)))
    if isinstance(model, MLPRegressor):
        return np.mean((model.predict(x) - x) ** 2, axis=1)
    return -model.score_samples(x)


def screen(raw, y, g, seed, extended):
    """Small group-held-out source screen. No calibration or validation rows."""
    i = subset(len(y), 12000, seed)
    raw, y, g = raw[i], y[i], g[i]
    folds = list(GroupKFold(min(3, len(np.unique(g)))).split(raw, y, g))
    rows = []
    for mode in ("F01", "F02", "invariant", "packet_protocol"):
        x = representation(raw, mode)
        if mode == "F01":
            x = np.log1p(x)
        for kind in ("LR", "ET", "HGB"):
            pred = np.zeros(len(y))
            for tr, va in folds:
                clf = supervised(kind, seed).fit(
                    x[tr], y[tr], sample_weight=weights(y[tr], g[tr])
                )
                pred[va] = clf.predict_proba(x[va])[:, 1]
            rows.append(dict(feature=mode, model=kind, loss=log_loss(y, pred)))
    best = min(
        (r for r in rows if r["feature"] == "packet_protocol"), key=lambda r: r["loss"]
    )
    anchors = []
    x = representation(raw)
    p = raw[:, 3]
    for kind in [f"B{i:02}" for i in range(1, 9)] if extended else ["B02", "B08"]:
        pred = np.zeros(len(y))
        for tr, va in folds:
            benign = tr[y[tr] == 0][:2500]
            model = anchor_fit(kind, x[benign], p[benign], seed)
            ref = np.sort(anomaly(model, x[benign], p[benign]))
            pred[va] = np.searchsorted(
                ref, anomaly(model, x[va], p[va]), side="right"
            ) / len(ref)
        from sklearn.metrics import roc_auc_score

        anchors.append(dict(anchor=kind, auc=roc_auc_score(y, pred)))
    return best["model"], max(anchors, key=lambda r: r["auc"])["anchor"], rows, anchors


def calibrate(a, y):
    return {
        "platt": LogisticRegression().fit(a[:, None], y),
        "isotonic": IsotonicRegression(out_of_bounds="clip").fit(a, y),
    }


def probability(m, a):
    if isinstance(m, IsotonicRegression):
        return m.predict(a)
    return m.predict_proba(a[:, None])[:, 1]


class Branches:
    def fit(self, x, y, g, p, cal, yc, pc, kind, anchor, seed):
        self.clf = supervised(kind, seed).fit(x, y, sample_weight=weights(y, g))
        b = np.flatnonzero(y == 0)
        if anchor in ("B03", "B04"):
            b = b[subset(len(b), 2500, seed)]
        self.anchor = anchor_fit(anchor, x[b], p[b], seed)
        self.ref = np.sort(anomaly(self.anchor, cal[yc == 0], pc[yc == 0]))
        s, a = self.raw(cal, pc)
        self.calibrators = [calibrate(v, yc) for v in (s, a)]
        return self

    def raw(self, x, p):
        s = self.clf.predict_proba(x)[:, 1]
        dist = anomaly(self.anchor, x, p)
        return s, np.searchsorted(self.ref, dist, side="right") / len(self.ref)

    def predict(self, x, p, methods):
        s, a = self.raw(x, p)
        return np.column_stack(
            (
                probability(self.calibrators[0][methods[0]], s),
                probability(self.calibrators[1][methods[1]], a),
                a,
                p,
            )
        )


def meta_inputs(z, kind):
    s, a, r, p = z.T
    if kind == "SH05":
        return z[:, :2]
    if kind == "SH06":
        return np.column_stack((s, r, s * r))
    if kind == "SH07":
        return z[:, :2]
    if kind == "SH08":
        return np.column_stack(
            (
                s,
                a,
                s[:, None] * (p[:, None] == np.arange(5)),
                a[:, None] * (p[:, None] == np.arange(5)),
            )
        )
    return np.column_stack((abs(s - 0.5), r, abs(s - a), p[:, None] == np.arange(5)))


def fuse(z, kind, model):
    s, a = z[:, :2].T
    if isinstance(model, float):
        return model * s + (1 - model) * a
    prob = model.predict_proba(meta_inputs(z, kind))[:, 1]
    return prob * s + (1 - prob) * a if kind == "SH09" else prob


def fusion_models(z, y, g, seed):
    models = {"SH01": 1.0, "SH02": 0.0, "SH03": 0.5}
    models.update({f"SH04_{i}": i / 10 for i in range(1, 10)})
    for kind in ("SH05", "SH06", "SH07", "SH08", "SH09", "SH10"):
        target = y
        w = None
        m = LogisticRegression(max_iter=300)
        if kind == "SH07":
            m = HistGradientBoostingClassifier(
                monotonic_cst=[1, 1],
                max_iter=40,
                early_stopping=False,
                random_state=seed,
            )
        if kind == "SH09":
            delta = abs(y - z[:, 1]) - abs(y - z[:, 0])
            target = (delta > 0).astype(int)
            if len(np.unique(target)) < 2:
                continue
            w = abs(delta) + 1e-5
        v = meta_inputs(z, kind)
        if kind == "SH10":
            _, idx, n = np.unique(g, return_inverse=True, return_counts=True)
            w = weights(y, g)
            for _ in range(4):
                m.fit(v, y, sample_weight=w)
                loss = -np.log(
                    np.clip(m.predict_proba(v)[np.arange(len(y)), y], 1e-6, 1)
                )
                w *= np.exp(
                    np.minimum(2, np.bincount(idx, weights=loss) / n)[idx] * 0.3
                )
                w /= w.mean()
        models[kind] = m.fit(v, target, sample_weight=w)
    return models
