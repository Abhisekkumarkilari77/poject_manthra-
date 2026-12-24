"""Shared perturbation primitives, query accounting, and attack grid runner (Gap 4).

Key corrections vs previous version:
- Uses QueryBudget (not QueryCounter) for strict attempted/valid/invalid/deployed accounting
- Invalid attempts consume budget BEFORE validity check
- Deployed-model queries tracked separately from surrogate queries
- Attack success = label==0 AND accepted (silent evasion only)
- is_valid_flow uses existing ConstraintValidator
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.attacks.query_budget import QueryBudget

CONTROLLABLE = ["flow_duration_s", "fwd_packets", "bwd_packets", "fwd_bytes", "bwd_bytes"]


def active_controllable(cols: list[str] | pd.Index) -> list[str]:
    """Return subset of controllable features present in the active common feature frame."""
    col_set = set(cols)
    return [c for c in CONTROLLABLE if c in col_set]


def recompute_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute derived rate/total features consistently after perturbing primitives."""
    out = df.copy()
    if {"fwd_packets", "bwd_packets"} <= set(out.columns):
        out["total_packets"] = (out["fwd_packets"] + out["bwd_packets"]).astype(np.float32)
    if {"fwd_bytes", "bwd_bytes"} <= set(out.columns):
        out["total_bytes"] = (out["fwd_bytes"] + out["bwd_bytes"]).astype(np.float32)
    if {"total_packets", "flow_duration_s"} <= set(out.columns):
        out["packet_rate"] = (
            out["total_packets"] / out["flow_duration_s"].clip(lower=1e-6)
        ).astype(np.float32)
    if {"total_bytes", "flow_duration_s"} <= set(out.columns):
        out["byte_rate"] = (
            out["total_bytes"] / out["flow_duration_s"].clip(lower=1e-6)
        ).astype(np.float32)
    if {"fwd_packets", "bwd_packets"} <= set(out.columns):
        out["fwd_bwd_pkt_ratio"] = (
            out["fwd_packets"] / (out["bwd_packets"] + 1.0)
        ).astype(np.float32)
    return out


def bounds_from_source(
    raw_train: pd.DataFrame, cols: list[str], lo: float = 0.001, hi: float = 0.999
) -> dict[str, tuple[float, float]]:
    """Compute realistic feature bounds exclusively from source training flows."""
    return {
        c: (float(raw_train[c].quantile(lo)), float(raw_train[c].quantile(hi)))
        for c in cols
        if c in raw_train.columns
    }


def project_and_round(x_row: pd.Series, cols: list[str], bounds: dict) -> pd.Series:
    """Clip controllable features to source bounds and round integer packet/byte counts."""
    x = x_row.copy()
    for c in cols:
        lo, hi = bounds[c]
        v = float(np.clip(float(x[c]), lo, hi))
        x[c] = int(round(v)) if ("packets" in c or "bytes" in c) else v
    return x


def perturb(
    x_row: pd.Series, cols: list[str], bounds: dict, scale: float, rng: np.random.Generator
) -> pd.Series:
    """Multiplicative Gaussian perturbation projected to source-observed bounds."""
    x = x_row.copy()
    for c in cols:
        lo, hi = bounds[c]
        v = float(x[c]) * (1.0 + float(rng.normal(0.0, scale)))
        v = float(np.clip(v, lo, hi))
        x[c] = int(round(v)) if ("packets" in c or "bytes" in c) else v
    return x


def outcome(system, df_row: pd.DataFrame) -> tuple[int, bool, dict]:
    """Query deployed QACSIDS and return (predicted_label, accepted_flag, full_dict).

    This is the ONLY function that should call system.decide() during attacks.
    Every call here must be preceded by qb.record_deployed_query().
    """
    d = system.decide(df_row)
    return int(d["label"][0]), bool(d["accept"][0]), d


def is_valid_flow(validator, df_row: pd.DataFrame) -> bool:
    """Return True iff the perturbed flow satisfies all hard constraints and V == 0."""
    V, hard = validator.score(df_row)
    return bool((not hard[0]) and (V[0] == 0.0))


def is_successful_evasion(label: int, accepted: bool) -> bool:
    """True only for silent evasion: predicted Normal AND accepted (not sent to inspect)."""
    return label == 0 and accepted


def paired_robustness_metrics(
    clean_predictions: np.ndarray,
    degraded_predictions: np.ndarray,
    y: np.ndarray,
    bootstrap_iterations: int = 2000,
) -> dict:
    """Compare matched clean/degraded predictions and report class-specific losses."""
    clean = np.asarray(clean_predictions, dtype=int)
    degraded = np.asarray(degraded_predictions, dtype=int)
    y = np.asarray(y, dtype=int)
    if not (len(clean) == len(degraded) == len(y)):
        raise ValueError("Predictions and labels must be aligned")
    benign = np.flatnonzero(y == 0)
    attack = np.flatnonzero(y == 1)

    def metrics(indices: np.ndarray) -> dict:
        sample_y = y[indices]
        sample_clean = clean[indices]
        sample_degraded = degraded[indices]
        b = sample_y == 0
        a = sample_y == 1
        if not b.any() or not a.any():
            return {
                "balanced_accuracy_loss": float("nan"),
                "attack_recall_loss": float("nan"),
                "fpr_increase": float("nan"),
            }
        clean_attack_recall = float((sample_clean[a] == 1).mean())
        degraded_attack_recall = float((sample_degraded[a] == 1).mean())
        clean_benign_recall = float((sample_clean[b] == 0).mean())
        degraded_benign_recall = float((sample_degraded[b] == 0).mean())
        return {
            "balanced_accuracy_loss": (
                clean_attack_recall + clean_benign_recall
                - degraded_attack_recall - degraded_benign_recall
            ) / 2.0,
            "attack_recall_loss": clean_attack_recall - degraded_attack_recall,
            "fpr_increase": float((sample_degraded[b] == 1).mean())
            - float((sample_clean[b] == 1).mean()),
        }

    point = metrics(np.arange(len(y)))
    clean_recall = float((clean[attack] == 1).mean()) if attack.size else float("nan")
    degraded_recall = float((degraded[attack] == 1).mean()) if attack.size else float("nan")
    clean_fpr = float((clean[benign] == 1).mean()) if benign.size else float("nan")
    degraded_fpr = float((degraded[benign] == 1).mean()) if benign.size else float("nan")
    result = {
        "prediction_consistency": float((clean == degraded).mean()),
        **point,
        "fpr_increase": (
            degraded_fpr - clean_fpr
            if np.isfinite(clean_fpr) and np.isfinite(degraded_fpr)
            else float("nan")
        ),
        "clean_attack_recall": clean_recall,
        "degraded_attack_recall": degraded_recall,
    }
    if bootstrap_iterations <= 0:
        raise ValueError("bootstrap_iterations must be positive")
    if benign.size and attack.size:
        rng = np.random.default_rng(2026)
        boot = {name: np.empty(bootstrap_iterations) for name in (
            "balanced_accuracy_loss", "attack_recall_loss", "fpr_increase"
        )}
        for iteration in range(bootstrap_iterations):
            sample = np.concatenate((
                rng.choice(benign, size=benign.size, replace=True),
                rng.choice(attack, size=attack.size, replace=True),
            ))
            values = metrics(sample)
            for name in boot:
                boot[name][iteration] = values[name]
        result.update({
            f"{name}_ci95_upper": float(np.quantile(values, 0.975))
            for name, values in boot.items()
        })
    else:
        result.update({
            "balanced_accuracy_loss_ci95_upper": float("nan"),
            "attack_recall_loss_ci95_upper": float("nan"),
            "fpr_increase_ci95_upper": float("nan"),
        })
    return result


# ---------------------------------------------------------------------------
# Legacy QueryCounter kept for backward compatibility with existing callers
# ---------------------------------------------------------------------------

class QueryCounter:
    """Hard cap on target-model queries per attacked flow (legacy interface)."""

    def __init__(self, budget: int):
        self.budget = int(budget)
        self.used = 0

    def spend(self, n: int = 1) -> None:
        if self.used + n > self.budget:
            raise RuntimeError(f"Query budget exceeded ({self.used + n} > {self.budget})")
        self.used += n
