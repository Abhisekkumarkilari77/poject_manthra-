"""TreeSHAP wrapper returning class-1 (Attack) probability attributions (Gap 5)."""

import numpy as np

try:
    import shap
except ImportError:  # pragma: no cover
    shap = None


class RFShap:
    """Interventional TreeSHAP wrapper for Random Forest probability outputs."""

    def __init__(self, rf, background: np.ndarray, max_bg: int = 200, seed: int = 42):
        if shap is None:
            raise ImportError("The 'shap' package is required for RFShap.")
        rng = np.random.default_rng(seed)
        bg_arr = np.asarray(background, dtype=np.float32)
        idx = rng.choice(len(bg_arr), min(max_bg, len(bg_arr)), replace=False)
        self.rf = rf
        self.bg = bg_arr[idx]
        self.exp = shap.TreeExplainer(
            rf,
            data=self.bg,
            feature_perturbation="interventional",
            model_output="probability",
        )

    def phi(self, X) -> np.ndarray:
        """Compute SHAP attributions of shape (n_samples, n_features) for Attack class."""
        arr = np.asarray(X, dtype=np.float32)
        sv = self.exp.shap_values(arr, check_additivity=False)
        if isinstance(sv, list):
            sv = sv[1]
        elif sv.ndim == 3:
            sv = sv[:, :, 1]
        return np.asarray(sv, dtype=np.float32)
