"""Bootstrap CIs, paired Wilcoxon tests, Holm correction, and hypothesis table (Phase 9)."""

import numpy as np
import pandas as pd
import yaml
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests


def bootstrap_ci(x, n: int = 5000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Return (mean, lower_ci, upper_ci) via percentile bootstrap."""
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    if len(arr) == 1:
        val = float(arr[0])
        return val, val, val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n, len(arr)))
    means = arr[idx].mean(axis=1)
    return (
        float(arr.mean()),
        float(np.quantile(means, alpha / 2.0)),
        float(np.quantile(means, 1.0 - alpha / 2.0)),
    )


def paired_test(a, b) -> dict:
    """Two-sided paired Wilcoxon signed-rank test on aligned per-run metric vectors."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    diff = a - b
    if len(a) < 5:
        return {
            "n_pairs": int(len(a)),
            "p_value": float("nan"),
            "mean_diff": float(diff.mean()) if len(diff) else float("nan"),
            "note": "too few pairs (<5) for reliable Wilcoxon test",
        }
    if np.allclose(diff, 0.0):
        return {
            "n_pairs": int(len(a)),
            "p_value": 1.0,
            "mean_diff": 0.0,
            "note": "zero difference across all pairs",
        }
    res = wilcoxon(a, b, zero_method="wilcox")
    return {
        "n_pairs": int(len(a)),
        "p_value": float(res.pvalue),
        "mean_diff": float(diff.mean()),
        "note": "ok",
    }


def holm(pvals) -> np.ndarray:
    """Apply Holm-Bonferroni step-down adjustment to finite p-values."""
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    mask = np.isfinite(p)
    if mask.any():
        out[mask] = multipletests(p[mask], method="holm")[1]
    return out


def decide(p_adj: float, alpha: float = 0.05, effect_ok: bool = True) -> str:
    """Pre-registered hypothesis decision rule."""
    if not np.isfinite(p_adj):
        return "inconclusive (insufficient pairs)"
    return "supported" if (p_adj < alpha and effect_ok) else "not supported / inconclusive"


def hypothesis_table(
    results: dict,
    hyp_path: str = "docs/hypotheses.yaml",
    out_path: str = "results/tables/hypotheses_outcome.csv",
) -> pd.DataFrame:
    """Generate hypotheses_outcome.csv from pre-registered docs/hypotheses.yaml."""
    with open(hyp_path, "r", encoding="utf-8") as f:
        hyp = yaml.safe_load(f)
    rows = []
    for k, v in hyp.items():
        entry = results.get(k, {})
        if isinstance(entry, str):
            entry = {"outcome": entry}
        rows.append(
            {
                "id": k,
                "gap": v["gap"],
                "claim": v["claim"],
                "outcome": entry.get("outcome", "not run"),
                "p_value": entry.get("p_value", float("nan")),
                "p_adj_holm": entry.get("p_adj_holm", float("nan")),
                "evidence": entry.get("evidence", ""),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    return df
