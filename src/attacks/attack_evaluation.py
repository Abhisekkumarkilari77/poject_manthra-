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
