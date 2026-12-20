"""Original, normalized, signed, and random-control deletion fidelity metrics."""

from __future__ import annotations

import numpy as np


def compute_deletion_metrics(
    p_orig: np.ndarray,
    p_masked: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, np.ndarray]:
    """Return original absolute drop, normalized drop, and signed predicted-class drop."""
    po = np.asarray(p_orig, dtype=np.float64)
    pm = np.asarray(p_masked, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=int)

    orig_drop = np.abs(po - pm)
    denom = np.maximum(po, 1.0 - po)
    denom = np.maximum(denom, 0.5)  # mathematically in [0.5, 1.0] for probabilities in [0, 1]
    norm_drop = orig_drop / denom

    # Predicted-class probability drop (positive = masking top-k features reduces confidence in predicted class)
    p_cls_orig = np.where(yp == 1, po, 1.0 - po)
    p_cls_mask = np.where(yp == 1, pm, 1.0 - pm)
    signed_drop = p_cls_orig - p_cls_mask

    return {
        "fidelity_orig": orig_drop,
        "fidelity_norm": norm_drop,
        "fidelity_signed": signed_drop,
        "denominator": denom,
    }
