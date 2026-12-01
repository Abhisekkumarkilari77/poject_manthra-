"""Strict matched-pair validation for SHAP reliability comparisons (Gap 5).

Each pair links an original sample to its modified counterpart.
Only valid perturbations enter adversarial and perturbation comparisons.
Cross-benchmark pairs use clean-vs-shifted within the same benchmark sample.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional
import hashlib
import numpy as np


@dataclass
class SHAPPair:
    pair_id: str
    experiment: str
    seed: int
    condition: str
    original_sample_id: int
    modified_sample_id: int
    validity_status: str          # valid | invalid | not_applicable
    model_hash: str
    feature_mapping_hash: str
    shap_config_hash: str
    phi_original: Optional[np.ndarray] = None
    phi_modified: Optional[np.ndarray] = None
    included_in_metrics: bool = False

    def is_usable(self) -> bool:
        return (
            self.validity_status in ("valid", "not_applicable")
            and self.phi_original is not None
            and self.phi_modified is not None
            and np.isfinite(self.phi_original).all()
            and np.isfinite(self.phi_modified).all()
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("phi_original", None)
        d.pop("phi_modified", None)
        return d


def make_pair_id(experiment: str, seed: int, condition: str, orig_id: int) -> str:
    key = f"{experiment}_{seed}_{condition}_{orig_id}"
    return hashlib.sha256(key.encode()).hexdigest()[:12]


def shap_config_hash(bg_hash: str, feature_names: list[str], max_bg: int) -> str:
    key = f"{bg_hash}|{'|'.join(feature_names)}|{max_bg}"
    return hashlib.sha256(key.encode()).hexdigest()[:12]


class PairCollection:
    """Accumulate and validate SHAP pairs for one condition."""

    def __init__(self, condition: str, experiment: str, seed: int):
        self.condition = condition
        self.experiment = experiment
        self.seed = seed
        self._pairs: list[SHAPPair] = []

    def add(self, pair: SHAPPair) -> None:
        self._pairs.append(pair)

    def usable_pairs(self) -> list[SHAPPair]:
        return [p for p in self._pairs if p.is_usable()]

    def n_usable(self) -> int:
        return len(self.usable_pairs())

    def phi_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (phi_original, phi_modified) arrays of shape (n_usable, n_features)."""
        pairs = self.usable_pairs()
        if not pairs:
            return np.empty((0, 0)), np.empty((0, 0))
        orig = np.stack([p.phi_original.reshape(-1) for p in pairs])
        mod = np.stack([p.phi_modified.reshape(-1) for p in pairs])
        return orig, mod

    def summary(self) -> dict:
        total = len(self._pairs)
        usable = self.n_usable()
        invalid = sum(1 for p in self._pairs if p.validity_status == "invalid")
        shap_failed = sum(
            1 for p in self._pairs
            if p.phi_original is None or p.phi_modified is None
        )
        return {
            "condition": self.condition,
            "experiment": self.experiment,
            "seed": self.seed,
            "total_pairs": total,
            "usable_pairs": usable,
            "invalid_perturbations": invalid,
            "shap_failures": shap_failed,
        }
