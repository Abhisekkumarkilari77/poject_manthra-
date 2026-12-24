"""Main Random Forest trainer and source-validation hyperparameter tuner (Phase 6)."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import ParameterSampler
from src.utils.leakage import DataSplit, require_source


def tune_rf(
    s_train: DataSplit,
    s_val: DataSplit,
    n_iter: int = 15,
    seed: int = 42,
    space: dict | None = None,
):
    """Randomised hyperparameter search evaluated exclusively on source_val."""
    require_source(s_train, "tune_rf_train")
    require_source(s_val, "tune_rf_val")
    if n_iter <= 0:
        raise ValueError(f"n_iter must be positive, got {n_iter}")
    if space is None:
        space = {
            "n_estimators": [100, 200, 400],
            "max_depth": [10, 20, 30, None],
            "min_samples_leaf": [1, 2, 5],
            "max_features": ["sqrt", 0.3, 0.5],
        }
    best = None
    best_f1 = -1.0
    history = []
    for params in ParameterSampler(space, n_iter=n_iter, random_state=seed):
        m = RandomForestClassifier(
            **params, class_weight="balanced", random_state=seed, n_jobs=-1
        ).fit(s_train.X, s_train.y)
        f1 = float(f1_score(s_val.y, m.predict(s_val.X), average="macro", zero_division=0))
        history.append({"params": params, "val_macro_f1": f1})
        if f1 > best_f1:
            best = (params, m)
            best_f1 = f1
    return best[0], best[1], history
