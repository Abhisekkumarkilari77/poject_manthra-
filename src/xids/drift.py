"""Drift statistics (RG04). Input change and changed input-label relation are measured separately."""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp

from src.monitoring.population_drift import psi


def input_change(reference, window) -> dict:
    """Mean over features of PSI, Jensen-Shannon distance and the KS statistic."""
    p, j, k = [], [], []
    for a, b in zip(np.asarray(reference).T, np.asarray(window).T):
        edges = np.unique(np.quantile(a, np.linspace(0, 1, 11)))
        edges = np.r_[-np.inf, edges[1:-1], np.inf] if len(edges) > 2 else np.array([-np.inf, a.mean(), np.inf])
        p.append(psi(a, b))
        j.append(jensenshannon(np.histogram(a, edges)[0] + 1e-9, np.histogram(b, edges)[0] + 1e-9))
        k.append(ks_2samp(a, b).statistic)
    return dict(psi=float(np.mean(p)), js=float(np.mean(j)), ks=float(np.mean(k)))


def relation_change(reference, y_reference, window, y_window, minimum: int = 20) -> tuple[float, float]:
    """Mean |P(attack|cell) difference| over coarse cells seen in both, and the window share those cells cover.

    High values mean the same kind of flow changed its label: real concept drift, not just new inputs.
    """
    edges = [np.unique(np.quantile(c, [.25, .5, .75])) for c in np.asarray(reference).T]
    code = lambda x: sum(np.searchsorted(e, c) * 4 ** i for i, (e, c) in enumerate(zip(edges, np.asarray(x).T)))
    a, b = code(reference), code(window)
    total = weight = 0.0
    for cell in np.intersect1d(a, b):
        ia, ib = a == cell, b == cell
        if ia.sum() >= minimum and ib.sum() >= minimum:
            total += ib.sum() * abs(y_reference[ia].mean() - y_window[ib].mean())
            weight += ib.sum()
    return (total / weight if weight else float("nan")), weight / len(b)


class Adwin:
    """Adaptive windowing over a stream of batch means (Bifet and Gavalda, 2007), Hoeffding-style bound."""

    def __init__(self, delta: float = 0.002):
        self.delta, self.values, self.sizes = delta, [], []

    def update(self, errors) -> bool:
        self.values.append(float(np.mean(errors)))
        self.sizes.append(len(errors))
        changed = False
        while len(self.values) > 1 and self._cut():
            self.values.pop(0)
            self.sizes.pop(0)
            changed = True
        return changed

    def _cut(self) -> bool:
        v, n = np.array(self.values), np.array(self.sizes, dtype=float)
        mean = (v * n).sum() / n.sum()
        variance, log = mean * (1 - mean), np.log(2 * np.log(max(n.sum(), 3)) / self.delta)
        for i in range(1, len(v)):
            n0, n1 = n[:i].sum(), n[i:].sum()
            m = 1 / (1 / n0 + 1 / n1)
            bound = np.sqrt(2 / m * variance * log) + 2 / (3 * m) * log
            if abs((v[:i] * n[:i]).sum() / n0 - (v[i:] * n[i:]).sum() / n1) > bound:
                return True
        return False
