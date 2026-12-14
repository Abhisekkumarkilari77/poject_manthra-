"""Core QACS-IDS architecture combining calibrated model, risk engine, and selective gate (Phase 5)."""

from dataclasses import asdict, dataclass
from pathlib import Path
import json
import time
import joblib
import numpy as np


@dataclass
class QACSConfig:
    """Frozen configuration for the three-signal risk engine and selective gate."""

    weights: tuple[float, float, float] = (1 / 3, 1 / 3, 1 / 3)
    tau: float = 0.5
    tau_e: float = 0.5
    threshold: float = 0.5


class QACSIDS:
    """Source-trained, frozen intrusion detector with three-signal selective abstention."""

    def __init__(self, preproc, clf, calibrator, uncertainty_fn, domain, validator, cfg: QACSConfig):
        self.pre = preproc
        self.clf = clf
        self.cal = calibrator
        self.unc = uncertainty_fn
        self.dom = domain
        self.val = validator
        self.cfg = cfg

    def signals(self, raw_df, *, timing=None):
        """Compute transformed matrix, calibrated attack probability, and U, D, V signals."""
        X = self.pre.transform(raw_df)
        p_raw = self.clf.predict_proba(X)[:, 1]
        p = self.cal.predict(p_raw) if self.cal is not None else p_raw
        if timing is not None:
            timing["inference_end"] = time.perf_counter()
        U = self.unc(p)
        D = self.dom.score(X)
        V, hard = self.val.score(raw_df)
        return X, p, U, D, V, hard

    def risk(self, U: np.ndarray, D: np.ndarray, V: np.ndarray) -> np.ndarray:
        """Compute weighted risk score R(x) = wu*U + wd*D + wv*V."""
        wu, wd, wv = self.cfg.weights
        return wu * U + wd * D + wv * V

    def decide(self, raw_df, *, timing=None) -> dict:
        """Return predictions, risk signals, accept/inspect flags, and explanation triggers."""
        _, p, U, D, V, hard = self.signals(raw_df, timing=timing)
        R = self.risk(U, D, V)
        accept = (R <= self.cfg.tau) & (~hard)
        label = (p >= self.cfg.threshold).astype(int)
        explain = (R > self.cfg.tau_e) | (~accept)
        return {
            "p": p,
            "U": U,
            "D": D,
            "V": V,
            "R": R,
            "hard_invalid": hard,
            "accept": accept,
            "label": label,
            "explain": explain,
        }

    def save_bundle(self, out_dir: str | Path, metadata: dict | None = None) -> Path:
        """Persist frozen model bundle for Phase 10 reproducibility."""
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        joblib.dump(getattr(self.pre, "inner", self.pre), d / "preprocessor.joblib")
        joblib.dump(self.clf, d / "rf.joblib")
        joblib.dump(self.cal, d / "calibrator.joblib")
        joblib.dump(self.dom, d / "domain_ref.joblib")
        with open(d / "risk_config.json", "w", encoding="utf-8") as f:
            json.dump(asdict(self.cfg), f, indent=2)
        if metadata is not None:
            with open(d / "metadata.json", "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2, default=str)
        return d
