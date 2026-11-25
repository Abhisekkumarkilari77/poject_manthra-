"""Source-only domain alignment to reduce cross-dataset feature shift.

Improvement rationale (evidence-based):
- Domain shift report shows PSI up to 3.93 (flow_duration_s) and KS up to 0.48
  (fwd_bwd_pkt_ratio) between CIC and UNSW.
- QuantileTransformer fitted on source_train maps each feature to a uniform
  distribution, making the representation more transfer-friendly.
- Critically: the transformer is fitted ONLY on source_train and then applied
  identically to source_val and target — no target statistics are used.
- This is a preprocessing step inside FrozenPipeline, so leakage rules hold.
"""

import numpy as np
from sklearn.preprocessing import QuantileTransformer
from src.utils.leakage import DataSplit, require_source


class SourceQuantileAligner:
    """Fit a QuantileTransformer on source_train; apply frozen to any split.

    Replaces RobustScaler in the preprocessing pipeline for numeric columns.
    Uses n_quantiles=1000 for stable mapping on 200k-row CIC source.
    """

    def __init__(self, n_quantiles: int = 1000, seed: int = 42):
        self.n_quantiles = n_quantiles
        self.seed = seed
        self._qt: QuantileTransformer | None = None
        self._frozen = False

    def fit(self, s_train: DataSplit) -> "SourceQuantileAligner":
        require_source(s_train, "quantile_aligner_fit")
        if s_train.role != "source_train":
            from src.utils.leakage import LeakageError
            raise LeakageError("SourceQuantileAligner must be fitted on source_train only.")
        X = np.asarray(s_train.X, dtype=np.float32)
        n_q = min(self.n_quantiles, len(X))
        self._qt = QuantileTransformer(
            n_quantiles=n_q,
            output_distribution="uniform",
            random_state=self.seed,
            subsample=min(200_000, len(X)),
        )
        self._qt.fit(X)
        self._frozen = True
        return self

    def transform(self, X) -> np.ndarray:
        if not self._frozen or self._qt is None:
            raise RuntimeError("Call fit() before transform().")
        X_arr = np.asarray(X, dtype=np.float32)
        # Replace NaN with 0 before transform (imputation already done upstream)
        X_arr = np.nan_to_num(X_arr, nan=0.0, posinf=0.0, neginf=0.0)
        return self._qt.transform(X_arr).astype(np.float32)

    def fit_transform(self, s_train: DataSplit) -> np.ndarray:
        self.fit(s_train)
        return self.transform(s_train.X)


def compute_shift_reduction(
    X_source: np.ndarray,
    X_target: np.ndarray,
    X_source_aligned: np.ndarray,
    X_target_aligned: np.ndarray,
    feature_names: list[str],
) -> list[dict]:
    """Report KS statistic before and after alignment for each feature."""
    from scipy.stats import ks_2samp

    rows = []
    n = min(5000, len(X_source), len(X_target))
    rng = np.random.default_rng(0)
    si = rng.choice(len(X_source), n, replace=False)
    ti = rng.choice(len(X_target), n, replace=False)

    for j, name in enumerate(feature_names):
        ks_before = float(ks_2samp(X_source[si, j], X_target[ti, j]).statistic)
        ks_after = float(
            ks_2samp(X_source_aligned[si, j], X_target_aligned[ti, j]).statistic
        )
        rows.append(
            {
                "feature": name,
                "ks_before": ks_before,
                "ks_after": ks_after,
                "ks_reduction": ks_before - ks_after,
            }
        )
    return rows
