"""Scikit-learn baseline models (Phase 6)."""

import time
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from src.utils.leakage import DataSplit, require_source


def get_models(seed: int = 42, model_cfg: dict | None = None) -> dict:
    """Instantiate the four classical ML baselines with balanced class weights."""
    cfg = model_cfg or {}
    dt_cfg = cfg.get("decision_tree", {})
    rf_cfg = cfg.get("random_forest", {})
    lr_cfg = cfg.get("logreg", {})
    svm_cfg = cfg.get("linear_svm", {})
    return {
        "decision_tree": DecisionTreeClassifier(
            max_depth=dt_cfg.get("max_depth", 20),
            class_weight=dt_cfg.get("class_weight", "balanced"),
            random_state=seed,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=rf_cfg.get("n_estimators", 200),
            max_depth=rf_cfg.get("max_depth", 20),
            min_samples_leaf=rf_cfg.get("min_samples_leaf", 2),
            max_features=rf_cfg.get("max_features", "sqrt"),
            class_weight=rf_cfg.get("class_weight", "balanced"),
            random_state=seed,
            n_jobs=rf_cfg.get("n_jobs", -1),
        ),
        "logreg": LogisticRegression(
            max_iter=lr_cfg.get("max_iter", 1000),
            class_weight=lr_cfg.get("class_weight", "balanced"),
        ),
        "linear_svm": CalibratedClassifierCV(
            LinearSVC(
                class_weight=svm_cfg.get("class_weight", "balanced"),
                dual=svm_cfg.get("dual", False),
                random_state=seed,
            ),
            cv=svm_cfg.get("cv", 3),
        ),
    }


def train_sklearn(name: str, model, s_train: DataSplit):
    """Fit a classical ML model strictly on source_train."""
    require_source(s_train, f"train_{name}")
    t0 = time.perf_counter()
    model.fit(s_train.X, s_train.y)
    return model, time.perf_counter() - t0
