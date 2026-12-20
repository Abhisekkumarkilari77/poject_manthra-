"""Class-conditional split conformal prediction sets (Gap 3)."""

from __future__ import annotations

import math
import numpy as np


class SplitConformalSelector:
    """Classwise finite-sample split conformal sets C(x) = {c : 1 - p_c(x) <= q_c}."""

    def __init__(self, alpha_0: float = 0.10, alpha_1: float = 0.10) -> None:
        self.alpha_0 = alpha_0
        self.alpha_1 = alpha_1
        self.q_0_: float = float("inf")
        self.q_1_: float = float("inf")
        self.n_0_: int = 0
        self.n_1_: int = 0

    def fit(self, p_attack: np.ndarray, y_true: np.ndarray) -> "SplitConformalSelector":
        p1 = np.clip(np.asarray(p_attack, dtype=np.float64), 0.0, 1.0)
        p0 = 1.0 - p1
        y = np.asarray(y_true, dtype=int)

        for cls_val, probs, alpha, attr_q, attr_n in [
            (0, p0, self.alpha_0, "q_0_", "n_0_"),
            (1, p1, self.alpha_1, "q_1_", "n_1_"),
        ]:
            mask = y == cls_val
            n_c = int(mask.sum())
            setattr(self, attr_n, n_c)
            if n_c == 0:
                setattr(self, attr_q, float("inf"))
                continue
            scores = np.sort(1.0 - probs[mask])
            k = int(math.ceil((n_c + 1) * (1.0 - alpha)))
            q = float("inf") if k > n_c else float(scores[max(0, k - 1)])
            setattr(self, attr_q, q)
        return self

    def predict_sets(self, p_attack: np.ndarray, y_pred: np.ndarray) -> dict[str, np.ndarray]:
        p1 = np.clip(np.asarray(p_attack, dtype=np.float64), 0.0, 1.0)
        p0 = 1.0 - p1
        yp = np.asarray(y_pred, dtype=int)

        in_0 = (1.0 - p0) <= self.q_0_
        in_1 = (1.0 - p1) <= self.q_1_
        size = in_0.astype(int) + in_1.astype(int)
        singleton_agree = ((size == 1) & (((yp == 0) & in_0) | ((yp == 1) & in_1)))
        return {
            "in_0": in_0,
            "in_1": in_1,
            "set_size": size,
            "singleton_agree": singleton_agree,
        }
