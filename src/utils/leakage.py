"""Programmatic enforcement of Gap 7 (leakage-free source-only calibration)."""

from dataclasses import dataclass
from pathlib import Path
import json
import time
import numpy as np


class LeakageError(RuntimeError):
    """Raised whenever target-domain data is accessed outside final evaluation."""


ALLOWED_FOR_TUNING = {"source_train", "source_calibration", "source_val"}


@dataclass(frozen=True)
class DataSplit:
    """Immutable split descriptor tagging every matrix with its domain role."""

    name: str
    role: str  # source_train | source_calibration | source_val | target_test
    X: object
    y: np.ndarray
    raw: object = None


AUDIT: list[dict] = []


def reset_audit() -> None:
    """Clear the global audit trail before starting a new experiment."""
    AUDIT.clear()


def audit(event: str, split: DataSplit) -> None:
    """Record an access event against a DataSplit."""
    AUDIT.append(
        {
            "t": time.time(),
            "event": event,
            "split": split.name,
            "role": split.role,
        }
    )


def require_source(split: DataSplit, purpose: str) -> None:
    """Guard tuning/calibration routines against target-domain leakage."""
    audit(purpose, split)
    if split.role not in ALLOWED_FOR_TUNING:
        raise LeakageError(
            f"'{purpose}' attempted on {split.role} data ({split.name})"
        )


def require_calibration_partition(split: DataSplit, purpose: str) -> None:
    """Enforce that probability calibration is fit on source_calibration only."""
    audit(purpose, split)
    if split.role != "source_calibration":
        raise LeakageError(
            f"'{purpose}' must use source_calibration partition, got {split.role} ({split.name})"
        )


def save_audit(path: str | Path) -> Path:
    """Persist the raw audit event log to JSON."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(AUDIT, f, indent=2)
    return p


def leakage_report(path: str | Path) -> bool:
    """Write structured leakage verification report; return True iff zero violations."""
    tuned_on_target = [
        e
        for e in AUDIT
        if e["role"] == "target_test" and e["event"] != "final_evaluation"
    ]
    rep = {
        "n_events": len(AUDIT),
        "violations": tuned_on_target,
        "passed": len(tuned_on_target) == 0,
        "events": list(AUDIT),
    }
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    return rep["passed"]


class FrozenPipeline:
    """Wrap an sklearn transformer; permit fit() on source_train only and lock on freeze()."""

    def __init__(self, pipe):
        self._pipe = pipe
        self._frozen = False

    def fit(self, split: DataSplit):
        require_source(split, "preprocessing_fit")
        if split.role != "source_train":
            raise LeakageError("preprocessing must be fit on source_train only")
        if self._frozen:
            raise LeakageError("pipeline is frozen")
        self._pipe.fit(split.raw)
        return self

    def freeze(self):
        self._frozen = True
        return self

    def transform(self, raw_df):
        if not self._frozen:
            raise LeakageError("transform before freeze")
        X = self._pipe.transform(raw_df)
        return np.asarray(X, dtype=np.float32)

    @property
    def inner(self):
        return self._pipe

    @property
    def is_frozen(self) -> bool:
        return self._frozen
