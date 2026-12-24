"""Statistical validation utilities for V9 cross-domain evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def holm_adjust(p_values: list[float] | np.ndarray) -> np.ndarray:
    """Apply Holm-Bonferroni step-down correction to a family of p-values."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p)
    adjusted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(p[idx]))
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return adjusted


def bootstrap_mean_ci(
    values: np.ndarray | list[float],
    iterations: int = 10_000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) via nonparametric percentile bootstrap."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(np.mean(arr))
    if arr.size == 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(iterations, arr.size))
    means = np.mean(arr[idx], axis=1)
    alpha = (1.0 - confidence) / 2.0
    return (
        mean,
        float(np.quantile(means, alpha)),
        float(np.quantile(means, 1.0 - alpha)),
    )


def paired_comparison(
    a: np.ndarray | list[float],
    b: np.ndarray | list[float],
    name: str,
    iterations: int = 10_000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, object]:
    """Compute paired diff (a - b), bootstrap CI, Cohen's dz, and Wilcoxon p."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    mask = np.isfinite(xa) & np.isfinite(xb)
    diff = xa[mask] - xb[mask]
    n = int(diff.size)
    if n == 0:
        return {
            "comparison": name,
            "n_pairs": 0,
            "mean_diff": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "cohens_dz": float("nan"),
            "p_raw": float("nan"),
        }
    mean_d, lo, hi = bootstrap_mean_ci(
        diff, iterations=iterations, confidence=confidence, seed=seed
    )
    sd = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    dz = mean_d / sd if sd > 0.0 else 0.0
    if np.allclose(diff, 0.0):
        p_raw = 1.0
    else:
        try:
            p_raw = float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
        except ValueError:
            p_raw = 1.0
    return {
        "comparison": name,
        "n_pairs": n,
        "mean_diff": mean_d,
        "ci95_low": lo,
        "ci95_high": hi,
        "cohens_dz": float(dz),
        "p_raw": p_raw,
    }


def apply_holm_to_results(rows: list[dict[str, object]]) -> pd.DataFrame:
    """Convert comparison rows to a DataFrame with Holm-adjusted p-values."""
    df = pd.DataFrame(rows)
    if df.empty or "p_raw" not in df.columns:
        return df
    df["p_holm"] = holm_adjust(df["p_raw"].fillna(1.0).to_numpy())
    df["significant_0_05"] = df["p_holm"] < 0.05
    return df
