"""Alarm thresholds from the scores of labelled normal flows."""
from __future__ import annotations

import numpy as np
from scipy.stats import beta


def upper_bound(k: int, n: int, confidence: float) -> float:
    """One-sided Clopper-Pearson upper limit for a rate with k events in n flows."""
    return 1.0 if k >= n else float(beta.ppf(confidence, k + 1, n - k))


def allowed(n: int, kind: str, value: float, limit: float = 0.05) -> int | None:
    """How many of n normal flows may raise an alarm. None = no threshold can meet the bound."""
    if kind == "quantile":
        return int(np.floor(value * n))
    ks = [k for k in range(n) if upper_bound(k, n, value) <= limit]
    return max(ks) if ks else None


def threshold(normal_scores, kind: str, value: float) -> float | None:
    """Alarm if score >= threshold. Tied scores are kept on the normal side, so the count is never above the allowed one."""
    s = np.sort(np.asarray(normal_scores, float))[::-1]
    k = allowed(len(s), kind, value) if len(s) else None
    return None if k is None else float(np.nextafter(s[k], np.inf))


def balanced_cut(y, score) -> float:
    """Cut with the highest balanced accuracy, halfway between the two neighbouring scores."""
    y, score = np.asarray(y), np.asarray(score, float)
    u = np.unique(score)
    cuts = np.r_[u[0] - 1e-9, (u[1:] + u[:-1]) / 2, u[-1] + 1e-9]
    return float(cuts[np.argmax([(score[y == 1] >= c).mean() + (score[y == 0] < c).mean() for c in cuts])])
