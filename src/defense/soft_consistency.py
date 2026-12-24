"""Continuous soft-consistency validity signal V_soft (Gap 2 Phase 6)."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge


class SoftConsistencyEstimator:
    """Source-fitted conditional feature reconstruction residual score in [0, 1]."""

    def __init__(self, alpha: float = 1.0, eps: float = 1e-8) -> None:
        self.alpha = alpha
        self.eps = eps
        self.models_: list[Ridge] = []
        self.scales_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "SoftConsistencyEstimator":
        arr = np.asarray(X, dtype=np.float64)
        n_features = arr.shape[1]
        self.models_ = []
        scales = np.empty(n_features, dtype=np.float64)
        for j in range(n_features):
            cols = [k for k in range(n_features) if k != j]
            m = Ridge(alpha=self.alpha)
            m.fit(arr[:, cols], arr[:, j])
            resid = np.abs(arr[:, j] - m.predict(arr[:, cols]))
            scales[j] = float(np.median(resid) + self.eps)
            self.models_.append(m)
        self.scales_ = scales
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        if self.scales_ is None or not self.models_:
            raise RuntimeError("SoftConsistencyEstimator must be fitted before score().")
        arr = np.asarray(X, dtype=np.float64)
        n_samples, n_features = arr.shape
        total = np.zeros(n_samples, dtype=np.float64)
        for j, m in enumerate(self.models_):
            cols = [k for k in range(n_features) if k != j]
            pred = m.predict(arr[:, cols])
            norm_err = np.abs(arr[:, j] - pred) / (self.scales_[j] + self.eps)
            total += np.minimum(1.0, norm_err)
        return total / float(n_features)
