"""Unlabeled adaptation. Only the source wrapper receives attack labels."""
from dataclasses import dataclass
import numpy as np
from scipy.special import expit, logit
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from src.features.scale_free_features import CONTRACT, representation


@dataclass(frozen=True)
class Config:
    strength: float = 0.5
    gamma: float = 0.5
    conditional: bool = True
    protect: bool = True
    rank: int = 1
    preserve: bool = True


def validate(x):
    if (
        x.ndim != 2
        or x.shape[1] != 4
        or not np.isfinite(x).all()
        or (x < 0).any()
        or not np.isin(x[:, 3], range(5)).all()
    ):
        raise ValueError("Expected seconds, packet counts and protocol only")


def fit_adaptation(
    source_features, target_unlabeled_features, feature_contract, configuration
):
    """Fit empirical positive quantiles with one map per supported protocol."""
    s, t, c = source_features, target_unlabeled_features, configuration
    validate(s)
    validate(t)
    if feature_contract != CONTRACT or not (
        0 <= c.strength <= 1 and 0 <= c.gamma <= 1 and 0 <= c.rank <= 2
    ):
        raise ValueError("Invalid adaptation configuration")
    maps = {}
    for j in (1, 2):
        for proto in [-1, 0, 1, 2, 3] if c.conditional else [-1]:

            def values(x):
                v = x[:, j] if proto == -1 else x[x[:, 3] == proto, j]
                return v[v > 0] if c.preserve else v

            a, b = values(s), values(t)
            if min(len(a), len(b)) < (1 if proto == -1 else 64):
                continue
            unique, count = np.unique(b, return_counts=True)
            # Right-continuous empirical CDF and generalized inverse.
            idx = (np.cumsum(count) * len(a) - 1) // len(b)
            maps[j, proto] = (unique, np.sort(a)[idx])
    return Transport(maps, c)


@dataclass
class Transport:
    maps: dict
    config: Config

    def transform(self, x):
        validate(x)
        out = x.astype(float, copy=True)
        if self.config.strength == 0:
            return out
        for j in (1, 2):
            for proto in np.unique(x[:, 3]):
                table = self.maps.get((j, proto), self.maps.get((j, -1)))
                if table is None:
                    continue
                mask = x[:, 3] == proto
                if self.config.preserve:
                    mask &= x[:, j] > 0
                v = x[mask, j]
                k, q = table
                mapped = q[np.maximum(0, np.searchsorted(k, v, side="right") - 1)]
                out[mask, j] = (
                    1 - self.config.strength
                ) * v + self.config.strength * mapped
        validate(out)
        if self.config.preserve and not np.array_equal(x == 0, out == 0):
            raise ValueError("Structural zero violation")
        return out


def linear(x, y):
    return LogisticRegression(class_weight="balanced", max_iter=300).fit(x, y)


def basis(w):
    _, s, v = np.linalg.svd(w, full_matrices=False)
    return v[s > 1e-9].T


@dataclass
class Adaptation:
    transport: Transport
    mean: np.ndarray
    matrix: np.ndarray
    diagnostics: dict

    def transform(self, x, target):
        z = representation(self.transport.transform(x) if target else x)
        z[:, :7] = (z[:, :7] - self.mean) @ self.matrix
        return z


def fit(source, y, unlabeled, c):
    ot = fit_adaptation(source, unlabeled, CONTRACT, c)
    mapped = ot.transform(unlabeled)
    a, b = representation(source)[:, :7], representation(mapped)[:, :7]
    mean = a.mean(0)
    x = np.vstack((a, b)) - mean
    d = np.r_[np.zeros(len(a)), np.ones(len(b))]
    eye = np.eye(7)
    q = basis(linear(a, y).coef_) if c.protect else np.empty((7, 0))
    domain = np.empty((7, 0))
    before = roc_auc_score(d, linear(x, d).decision_function(x))
    for _ in range(c.rank if c.gamma else 0):
        residual = eye - domain @ domain.T
        w = linear(x @ residual, d).coef_ @ residual @ (eye - q @ q.T)
        if np.linalg.norm(w) < 1e-8:
            break
        domain = basis(np.vstack((domain.T, w)))
        if (
            roc_auc_score(
                d,
                linear(x @ (eye - domain @ domain.T), d).decision_function(
                    x @ (eye - domain @ domain.T)
                ),
            )
            <= 0.55
        ):
            break
    hard = eye - domain @ domain.T
    P = eye - c.gamma * domain @ domain.T
    if not (
        np.allclose(hard @ hard, hard)
        and np.allclose(P, P.T)
        and np.allclose(domain.T @ domain, np.eye(domain.shape[1]))
        and np.allclose(P @ q, q)
    ):
        raise ValueError("Projection validation failed")
    stats = dict(
        domain_fit_auc_before=before,
        domain_fit_auc_after=roc_auc_score(
            d, linear(x @ P, d).decision_function(x @ P)
        ),
        retained_rank=int(np.linalg.matrix_rank(P)),
        protected_rank=q.shape[1],
        removed_directions=domain.shape[1],
        zero_changes=int(np.sum((unlabeled == 0) != (mapped == 0))),
        source_auc_before=roc_auc_score(y, linear(a, y).decision_function(a)),
        source_auc_after=roc_auc_score(y, linear(a @ P, y).decision_function(a @ P)),
    )
    return Adaptation(ot, mean, P, stats)


def diagnostics(s, t, model):
    mapped = model.transport.transform(t)
    for j in (1, 2):
        a, b, v = s[:, j], t[:, j], mapped[:, j]
        yield dict(
            column=["forward", "backward"][j - 1],
            source_zero=(a == 0).mean(),
            target_zero=(b == 0).mean(),
            target_after_zero=(v == 0).mean(),
            ks_before=ks_2samp(a, b, method="asymp").statistic,
            ks_after=ks_2samp(a, v, method="asymp").statistic,
            wasserstein_before=wasserstein_distance(a, b),
            wasserstein_after=wasserstein_distance(a, v),
            source_p99=np.quantile(a, 0.99),
            target_p99=np.quantile(b, 0.99),
        )


def subset(n, limit, seed):
    return np.random.default_rng(seed).choice(n, min(n, limit), replace=False)


def search(raw, y, groups, seed):
    """Small source pseudo-domains, shared across the two adapted architectures."""
    idx = subset(len(y), 6000, seed)
    x, y, g = raw[idx], y[idx], groups[idx]
    folds = list(GroupKFold(min(3, len(np.unique(g)))).split(x, y, g))
    # Axial screen, plus matched controls for each safeguard.
    grid = [Config(l, 0.5) for l in (0, 0.25, 0.5, 0.75, 1)]
    grid.extend(Config(0.5, h) for h in (0, 0.25, 0.75, 1))
    grid.extend(
        [
            Config(0, 0),
            Config(1, 1, False, False),
            Config(0.5, 0.5, False),
            Config(rank=2),
            Config(protect=False),
            Config(preserve=False),
        ]
    )
    rows = []
    for c in grid:
        losses = []
        for tr, va in folds:
            if len(np.unique(y[tr])) < 2 or len(np.unique(y[va])) < 2:
                continue
            m = fit(x[tr], y[tr], x[va], c)
            clf = linear(m.transform(x[tr], False), y[tr])
            h = clf.predict(m.transform(x[va], True))
            recall = h[y[va] == 1].mean()
            fpr = h[y[va] == 0].mean()
            score = (1 + recall - fpr) / 2
            info = m.diagnostics
            loss = (
                1
                - score
                + 0.1 * abs(info["domain_fit_auc_after"] - 0.5)
                + 0.1 * max(0, info["source_auc_before"] - info["source_auc_after"])
                + 0.005 * (c.strength + c.gamma * c.rank)
            )
            losses.append((loss, score, recall, fpr))
        if losses:
            rows.append(
                dict(
                    **vars(c),
                    folds=len(losses),
                    **dict(zip(("loss", "ba", "recall", "fpr"), np.mean(losses, 0)))
                )
            )
    if not rows:
        raise ValueError("No usable source pseudo-domains")
    # Compare identity and single-stage controls separately from joint adaptation.
    best = min(
        (
            r
            for r in rows
            if r["strength"]
            and r["gamma"]
            and r["protect"]
            and r["preserve"]
            and r["gamma"] < 1
        ),
        key=lambda r: r["loss"],
    )
    return Config(**{k: best[k] for k in vars(Config())}), rows


def adjust(p, source_prior, target_prior):
    return expit(
        logit(np.clip(p, 1e-7, 1 - 1e-7)) + logit(target_prior) - logit(source_prior)
    )


def prior_em(p, source_prior):
    if (
        not 0 < source_prior < 1
        or len(p) == 0
        or not np.isfinite(p).all()
        or np.std(p) < 1e-5
    ):
        return source_prior, False
    estimates = []
    for start in (0.1, 0.5, 0.9):
        prior = start
        for _ in range(150):
            new = np.clip(adjust(p, source_prior, prior).mean(), 0.01, 0.99)
            if abs(new - prior) < 1e-6:
                break
            prior = new
        else:
            return source_prior, False
        estimates.append(new)
    stable = np.ptp(estimates) < 0.001 and 0.01 < new < 0.99
    return (new, True) if stable else (source_prior, False)
