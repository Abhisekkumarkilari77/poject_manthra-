"""Source-validation-only probability calibration (Phase 6 & Gap 7)."""

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from src.utils.leakage import DataSplit, require_source


class ProbCalibrator:
    """Fit Isotonic or Platt scaling strictly on source validation probabilities."""

    def __init__(self, method: str = "isotonic"):
        if method not in {"isotonic", "platt"}:
            raise ValueError(f"Unsupported calibration method: {method}")
        self.method = method
        self.m = None

    def fit(self, p_val: np.ndarray, y_val: np.ndarray, s_val: DataSplit):
        require_source(s_val, "probability_calibration")
        p_val = np.asarray(p_val, dtype=float)
        if self.method == "isotonic":
            self.m = IsotonicRegression(out_of_bounds="clip").fit(p_val, y_val)
        else:
            p_clip = np.clip(p_val, 1e-6, 1.0 - 1e-6)
            z = np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1)
            self.m = LogisticRegression().fit(z, y_val)
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        if self.method == "isotonic":
            return np.clip(self.m.predict(p), 0.0, 1.0)
        p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
        z = np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1)
        return self.m.predict_proba(z)[:, 1]
