"""Source-only probability calibration (Phase 6 & Gap 7)."""

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from src.utils.leakage import DataSplit, require_calibration_partition, require_source


class ProbCalibrator:
    """Fit on source_calibration. Legacy source_val use requires explicit opt-in."""

    def __init__(self, method: str = "isotonic"):
        if method not in {"isotonic", "platt"}:
            raise ValueError(f"Unsupported calibration method: {method}")
        self.method = method
        self.m = None

    def fit(self, probabilities: np.ndarray, labels: np.ndarray, source_split: DataSplit, *, legacy: bool = False):
        if legacy and source_split.role == "source_val":
            require_source(source_split, "legacy_probability_calibration")
        else:
            require_calibration_partition(source_split, "probability_calibration")
        probabilities = np.asarray(probabilities, dtype=float)
        if self.method == "isotonic":
            self.m = IsotonicRegression(out_of_bounds="clip").fit(
                probabilities, labels
            )
        else:
            p_clip = np.clip(probabilities, 1e-6, 1.0 - 1e-6)
            z = np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1)
            self.m = LogisticRegression().fit(z, labels)
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        if self.method == "isotonic":
            return np.clip(self.m.predict(p), 0.0, 1.0)
        p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
        z = np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1)
        return self.m.predict_proba(z)[:, 1]
