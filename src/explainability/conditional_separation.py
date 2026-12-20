"""Support-aware correctness separation estimates (overall and class-conditional)."""

from __future__ import annotations

import numpy as np


def separation_estimate(
    scores: np.ndarray,
    correct: np.ndarray,
    min_support: int = 20,
) -> dict[str, object]:
    """Compute mean(correct) - mean(incorrect), marking undefined if group < min_support."""
    s = np.asarray(scores, dtype=np.float64)
    c = np.asarray(correct, dtype=bool)
    c_vals = s[c]
    i_vals = s[~c]
    n_c = int(len(c_vals))
    n_i = int(len(i_vals))
    if n_c < min_support or n_i < min_support:
        reason = "insufficient_correct" if n_c < min_support else "insufficient_incorrect"
        if n_c < min_support and n_i < min_support:
            reason = "insufficient_both"
        return {
            "status": "undefined",
            "reason": reason,
            "n_correct": n_c,
            "n_incorrect": n_i,
            "correct_mean": float(np.mean(c_vals)) if n_c > 0 else float("nan"),
            "incorrect_mean": float(np.mean(i_vals)) if n_i > 0 else float("nan"),
            "separation": float("nan"),
        }
    cm = float(np.mean(c_vals))
    im = float(np.mean(i_vals))
    return {
        "status": "defined",
        "reason": "ok",
        "n_correct": n_c,
        "n_incorrect": n_i,
        "correct_mean": cm,
        "incorrect_mean": im,
        "separation": cm - im,
    }


def class_conditional_separation(
    scores: np.ndarray,
    correct: np.ndarray,
    y_pred: np.ndarray,
    min_support: int = 20,
) -> list[dict[str, object]]:
    """Compute separation separately within predicted Benign (0) and Attack (1)."""
    yp = np.asarray(y_pred, dtype=int)
    rows = []
    for cls_val in (0, 1):
        mask = yp == cls_val
        res = separation_estimate(scores[mask], correct[mask], min_support=min_support)
        res["predicted_class"] = cls_val
        rows.append(res)
    return rows
