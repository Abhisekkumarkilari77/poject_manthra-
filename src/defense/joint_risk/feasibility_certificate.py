"""J6: Exact Mathematical Feasibility Certificate for Gap 3 Selective Policies."""

from __future__ import annotations

import numpy as np


def compute_feasibility_certificate(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_coverage: float,
    max_accepted_fpr: float,
) -> dict:
    """Compute exact optimistic feasibility bounds assuming an oracle abstention policy."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    n = int(len(yt))
    tp_base = int(((yt == 1) & (yp == 1)).sum())
    fp_base = int(((yt == 0) & (yp == 1)).sum())
    tn_base = int(((yt == 0) & (yp == 0)).sum())
    fn_base = int(((yt == 1) & (yp == 0)).sum())
    n_neg = fp_base + tn_base

    max_rejection_budget = int(np.floor((1.0 - float(target_coverage)) * n))
    # Under accepted_fpr = fp_acc / (fp_acc + tn_acc) <= cap, keeping all TNs maximizes denominator:
    # fp_acc <= cap * tn_base / (1 - cap)
    if max_accepted_fpr >= 1.0:
        max_allowed_fp = fp_base
    elif tn_base == 0:
        max_allowed_fp = 0
    else:
        max_allowed_fp = int(np.floor((max_accepted_fpr * tn_base) / max(1e-12, 1.0 - max_accepted_fpr)))

    min_fp_to_reject = max(0, fp_base - max_allowed_fp)
    oracle_feasible = (min_fp_to_reject <= max_rejection_budget) and (n_neg > 0)

    # Best possible accepted FPR if we spend the entire rejection budget removing FPs only
    best_fp_after_budget = max(0, fp_base - max_rejection_budget)
    best_denom = best_fp_after_budget + tn_base
    oracle_min_fpr = float(best_fp_after_budget / best_denom) if best_denom > 0 else 1.0

    blocking = "feasible"
    if n_neg == 0:
        blocking = "undefined_denominator"
    elif min_fp_to_reject > max_rejection_budget:
        blocking = "fpr_budget_exceeded"

    return {
        "n": n,
        "target_coverage": float(target_coverage),
        "max_accepted_fpr": float(max_accepted_fpr),
        "tp_base": tp_base,
        "fp_base": fp_base,
        "tn_base": tn_base,
        "fn_base": fn_base,
        "base_fpr": float(fp_base / n_neg) if n_neg > 0 else 0.0,
        "max_rejection_budget": max_rejection_budget,
        "min_fp_to_reject": min_fp_to_reject,
        "oracle_min_fpr_at_coverage": oracle_min_fpr,
        "oracle_feasible": bool(oracle_feasible),
        "blocking_constraint": blocking,
    }
