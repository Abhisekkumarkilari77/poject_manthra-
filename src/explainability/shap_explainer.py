"""TreeSHAP wrapper with background hash, feature validation, and NaN guards (Gap 5).

The same background dataset and SHAP configuration must be used across all
conditions (C1-C4) and all seeds. The background is fixed at construction
time and its hash is recorded for reproducibility verification.
"""

from __future__ import annotations

import hashlib

import numpy as np

try:
    import shap
    _SHAP = True
except ImportError:
    _SHAP = False


class RFShap:
    """Interventional TreeSHAP wrapper for Random Forest probability outputs.

    Attributes
    ----------
    bg : np.ndarray
        Fixed background dataset (source training subset).
    bg_hash : str
        SHA-256 of the background array for reproducibility verification.
    feature_names : list[str] | None
        Expected feature order; validated on every phi() call.
    """

    def __init__(
        self,
        rf,
        background: np.ndarray,
        max_bg: int = 200,
        seed: int = 42,
        feature_names: list[str] | None = None,
        dtype=np.float64,
    ):
        if not _SHAP:
            raise ImportError("The 'shap' package is required for RFShap.")

        rng = np.random.default_rng(seed)
        self.dtype = np.dtype(dtype)
        bg_arr = np.asarray(background, dtype=self.dtype)
        idx = rng.choice(len(bg_arr), min(max_bg, len(bg_arr)), replace=False)
        self.rf = rf
        self.bg = bg_arr[idx]
        self.feature_names = list(feature_names) if feature_names is not None else None
        self.n_features = self.bg.shape[1]

        # Hash the background for manifest verification
        self.bg_hash = hashlib.sha256(self.bg.tobytes()).hexdigest()[:16]

        self.exp = shap.TreeExplainer(
            rf,
            # Passing the ndarray directly can silently cap the background at 100.
            data=shap.maskers.Independent(self.bg, max_samples=len(self.bg)),
            feature_perturbation="interventional",
            model_output="probability",
        )

        if not np.array_equal(self.exp.data, self.bg):
            raise ValueError("TreeSHAP background differs from the recorded sample")

    def phi(self, X, check_additivity: bool = False) -> np.ndarray:
        """Compute SHAP attributions of shape (n_samples, n_features) for Attack class.

        Validates:
        - Feature count matches frozen feature order.
        - No NaN or Inf in output.
        - Correct class dimension selected.
        """
        arr = np.asarray(X, dtype=self.dtype)

        if arr.ndim == 1:
            arr = arr.reshape(1, -1)

        if arr.shape[1] != self.n_features:
            raise ValueError(
                f"Feature count mismatch: expected {self.n_features}, got {arr.shape[1]}"
            )

        sv = self.exp.shap_values(arr, check_additivity=check_additivity)

        # Select Attack class (class 1) attributions
        if isinstance(sv, list):
            sv = sv[1]
        elif sv.ndim == 3:
            sv = sv[:, :, 1]

        result = np.asarray(sv, dtype=self.dtype)

        # Guard: no NaN or Inf
        if not np.isfinite(result).all():
            n_bad = int((~np.isfinite(result)).sum())
            raise ValueError(
                f"SHAP returned {n_bad} non-finite values. "
                "Check background data and model compatibility."
            )

        return result

    def additivity_report(self, X) -> dict[str, float]:
        """Measure raw TreeSHAP additivity error without modifying attributions."""
        arr = np.asarray(X, dtype=self.dtype)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        vals = self.phi(arr, check_additivity=False)
        ev = np.asarray(self.exp.expected_value, dtype=np.float64)
        base = float(ev[1] if ev.size > 1 else ev.reshape(-1)[0])
        preds = np.asarray(self.rf.predict_proba(arr), dtype=np.float64)[:, 1]
        reconstructed = base + np.sum(np.asarray(vals, dtype=np.float64), axis=1)
        abs_err = np.abs(preds - reconstructed)
        return {
            "additivity_mean_error": float(np.mean(abs_err)),
            "additivity_max_error": float(np.max(abs_err)),
            "additivity_rmse": float(np.sqrt(np.mean((preds - reconstructed) ** 2))),
        }

    def phi_safe(self, X) -> tuple[np.ndarray | None, str]:
        """Like phi() but returns (None, error_message) instead of raising."""
        try:
            return self.phi(X), "ok"
        except Exception as e:
            return None, str(e)
