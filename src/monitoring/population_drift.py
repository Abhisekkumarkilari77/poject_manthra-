"""Population Stability Index (PSI) and Kolmogorov-Smirnov drift monitor."""

import numpy as np
from scipy.stats import ks_2samp


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index between reference and window feature arrays."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = expected[np.isfinite(expected)]
    actual = actual[np.isfinite(actual)]
    if len(expected) < 2 or len(actual) < 2:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(expected, quantiles))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    e_counts, _ = np.histogram(expected, bins=edges)
    a_counts, _ = np.histogram(actual, bins=edges)
    e_pct = np.clip(e_counts / max(len(expected), 1), 1e-6, None)
    a_pct = np.clip(a_counts / max(len(actual), 1), 1e-6, None)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


class WindowDriftMonitor:
    """Compare target/window feature distributions against frozen source reference."""

    def __init__(self, X_ref: np.ndarray, feature_names: list[str] | None = None):
        self.X_ref = np.asarray(X_ref, dtype=np.float32)
        self.feature_names = feature_names or [f"f{i}" for i in range(self.X_ref.shape[1])]

    def evaluate(self, X_win: np.ndarray) -> dict:
        X_win = np.asarray(X_win, dtype=np.float32)
        if self.X_ref.ndim != 2 or X_win.ndim != 2:
            raise ValueError("Reference and window features must be 2D matrices.")
        if self.X_ref.shape[1] != X_win.shape[1]:
            raise ValueError(
                "Reference and window feature matrices must have matching columns."
            )
        if len(self.feature_names) != self.X_ref.shape[1]:
            raise ValueError(
                "Feature-name count must match the reference feature dimension."
            )
        per_feature = []
        for j, name in enumerate(self.feature_names):
            ref_col = self.X_ref[:, j]
            win_col = X_win[:, j]
            ks_stat, ks_p = ks_2samp(ref_col[:5000], win_col[:5000])
            per_feature.append(
                {
                    "feature": name,
                    "psi": psi(ref_col, win_col),
                    "ks_stat": float(ks_stat),
                    "ks_pvalue": float(ks_p),
                }
            )
        return {
            "mean_psi": float(np.mean([r["psi"] for r in per_feature])),
            "max_psi": float(np.max([r["psi"] for r in per_feature])),
            "mean_ks": float(np.mean([r["ks_stat"] for r in per_feature])),
            "per_feature": per_feature,
        }
