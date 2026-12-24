"""Predictive uncertainty signal U(x) using normalized binary Shannon entropy."""

import numpy as np


def uncertainty(p_attack: np.ndarray) -> np.ndarray:
    """Return normalized binary entropy in [0, 1] from attack probabilities."""
    p = np.clip(np.asarray(p_attack, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    h = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p)) / np.log(2.0)
    return np.clip(h, 0.0, 1.0).astype(np.float32)
