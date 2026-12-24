"""Stacking ensemble: RF + ExtraTrees + HistGradientBoosting with leakage-safe fitting.

Improvement rationale (evidence-based):
- RF alone achieves ~47.9% Macro-F1 on UNSW (E1 baseline seed 11).
- Ensemble diversity via three complementary learners reduces variance and
  improves minority-class recall without requiring new data.
- HistGradientBoosting handles missing values natively and is robust to
  feature scale differences — directly addressing the high PSI/KS shift.
- Meta-learner is fitted on source_val only (leakage-free).
"""

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from src.utils.leakage import DataSplit, require_source


class StackingEnsemble:
    """Three-base stacking ensemble with logistic meta-learner.

    Base learners are fitted on source_train.
    Meta-learner is fitted on source_val OOF probabilities (leakage-free).
    """

    def __init__(
        self,
        seed: int = 42,
        rf_params: dict | None = None,
        et_params: dict | None = None,
        hgb_params: dict | None = None,
    ):
        self.seed = seed
        rf_p = rf_params or {}
        et_p = et_params or {}
        hgb_p = hgb_params or {}

        self.base_learners = {
            "rf": RandomForestClassifier(
                n_estimators=rf_p.get("n_estimators", 300),
                max_depth=rf_p.get("max_depth", 20),
                min_samples_leaf=rf_p.get("min_samples_leaf", 2),
                max_features=rf_p.get("max_features", "sqrt"),
                class_weight=rf_p.get("class_weight", "balanced"),
                random_state=seed,
                n_jobs=-1,
            ),
            "et": ExtraTreesClassifier(
                n_estimators=et_p.get("n_estimators", 300),
                max_depth=et_p.get("max_depth", 20),
                min_samples_leaf=et_p.get("min_samples_leaf", 2),
                max_features=et_p.get("max_features", "sqrt"),
                class_weight=et_p.get("class_weight", "balanced"),
                random_state=seed,
                n_jobs=-1,
            ),
            "hgb": HistGradientBoostingClassifier(
                max_iter=hgb_p.get("max_iter", 200),
                max_depth=hgb_p.get("max_depth", 8),
                learning_rate=hgb_p.get("learning_rate", 0.05),
                min_samples_leaf=hgb_p.get("min_samples_leaf", 20),
                l2_regularization=hgb_p.get("l2_regularization", 0.1),
                class_weight=hgb_p.get("class_weight", "balanced"),
                random_state=seed,
                early_stopping=False,
            ),
        }
        self.meta = LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=1000, random_state=seed
        )
        self._fitted = False

    def fit(self, s_train: DataSplit, s_val: DataSplit) -> "StackingEnsemble":
        """Fit base learners on source_train; fit meta-learner on source_val OOF probs."""
        require_source(s_train, "ensemble_fit_train")
        require_source(s_val, "ensemble_fit_val")

        X_tr = np.asarray(s_train.X, dtype=np.float32)
        y_tr = np.asarray(s_train.y, dtype=int)
        X_va = np.asarray(s_val.X, dtype=np.float32)
        y_va = np.asarray(s_val.y, dtype=int)

        for clf in self.base_learners.values():
            clf.fit(X_tr, y_tr)

        # Build meta-features from source_val predictions only
        meta_X = self._base_proba(X_va)
        self.meta.fit(meta_X, y_va)
        self._fitted = True
        return self

    def _base_proba(self, X: np.ndarray) -> np.ndarray:
        """Stack attack-class probabilities from all base learners."""
        cols = []
        for clf in self.base_learners.values():
            cols.append(clf.predict_proba(X)[:, 1])
        return np.column_stack(cols)

    def predict_proba(self, X) -> np.ndarray:
        """Return [P(benign), P(attack)] using the meta-learner."""
        X_arr = np.asarray(X, dtype=np.float32)
        meta_X = self._base_proba(X_arr)
        return self.meta.predict_proba(meta_X)

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def base_proba_attack(self, X) -> np.ndarray:
        """Return per-base-learner attack probabilities for diagnostics."""
        return self._base_proba(np.asarray(X, dtype=np.float32))

    @property
    def rf(self):
        """Expose RF base learner for SHAP and QACS compatibility."""
        return self.base_learners["rf"]


def tune_ensemble(
    s_train: DataSplit,
    s_val: DataSplit,
    n_iter: int = 8,
    seed: int = 42,
) -> tuple[dict, "StackingEnsemble", list[dict]]:
    """Light randomised search over ensemble hyperparameters on source_val only."""
    require_source(s_train, "tune_ensemble_train")
    require_source(s_val, "tune_ensemble_val")

    from sklearn.model_selection import ParameterSampler

    space = {
        "n_estimators": [200, 300, 400],
        "max_depth": [10, 20, None],
        "hgb_lr": [0.03, 0.05, 0.1],
        "hgb_max_iter": [100, 200],
    }
    best_params, best_model, best_f1 = None, None, -1.0
    history = []

    for params in ParameterSampler(space, n_iter=n_iter, random_state=seed):
        rf_p = {
            "n_estimators": params["n_estimators"],
            "max_depth": params["max_depth"],
        }
        et_p = {
            "n_estimators": params["n_estimators"],
            "max_depth": params["max_depth"],
        }
        hgb_p = {
            "max_iter": params["hgb_max_iter"],
            "learning_rate": params["hgb_lr"],
        }
        ens = StackingEnsemble(seed=seed, rf_params=rf_p, et_params=et_p, hgb_params=hgb_p)
        ens.fit(s_train, s_val)
        p_va = ens.predict_proba(s_val.X)[:, 1]
        f1 = float(f1_score(s_val.y, p_va >= 0.5, average="macro", zero_division=0))
        history.append({"params": params, "val_macro_f1": f1})
        if f1 > best_f1:
            best_f1 = f1
            best_params = params
            best_model = ens

    return best_params, best_model, history
