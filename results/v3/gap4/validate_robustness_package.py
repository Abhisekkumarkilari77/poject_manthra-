"""Phase 2: Closed-fail robustness package validator (Gap 4 V3).

Verifies:
- Exact 72-config grid (2 directions x 3 seeds x 3 attacks x 4 budgets)
- Parent 200-tree model hash & non-synthetic provenance
- Derived-feature arithmetic identities (total_packets, packet_rate, fwd_bwd_pkt_ratio)
- QueryBudget accounting invariants (attempted == valid + invalid, deployed <= budget)
- Unique (experiment, seed, attack_type, budget, orig_flow_id) keys
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

EXPECTED_EXPERIMENTS = {"E1", "E3"}
EXPECTED_SEEDS = {11, 22, 42}
EXPECTED_ATTACKS = {"transfer", "score", "label"}
EXPECTED_BUDGETS = {25, 50, 100, 250}
FEATURE_COLS = [
    "flow_duration_s",
    "fwd_packets",
    "bwd_packets",
    "total_packets",
    "packet_rate",
    "fwd_bwd_pkt_ratio",
]


def row_input_sha256(row_values: np.ndarray) -> str:
    arr = np.asarray(row_values, dtype=np.float32)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def validate_robustness_dataframe(
    df: pd.DataFrame,
    expected_model_hashes: dict[tuple[str, int], str] | None = None,
    expected_rows_per_config: int = 200,
) -> dict:
    """Validate every observation row and summary invariant; raise ValueError on any failure."""
    errors: list[str] = []

    if df.empty:
        raise ValueError("Robustness dataframe is empty.")

    # 1. Non-synthetic & 200-tree check
    if "data_mode" in df.columns and (df["data_mode"] != "real").any():
        errors.append("Non-real data_mode rows detected.")
    if "n_estimators" in df.columns and (df["n_estimators"] != 200).any():
        errors.append("Non-200-tree model rows detected.")

    if expected_model_hashes is not None and "model_hash" in df.columns:
        for (exp, seed), expected_h in expected_model_hashes.items():
            sub = df[(df["experiment"] == exp) & (df["seed"] == seed)]
            if len(sub) > 0 and not (sub["model_hash"] == expected_h).all():
                errors.append(f"Model hash mismatch for {exp} seed {seed}.")

    # 2. Grid completeness & uniqueness
    key_cols = ["experiment", "seed", "attack_type", "budget", "orig_flow_id"]
    if df.duplicated(subset=key_cols).any():
        n_dup = int(df.duplicated(subset=key_cols).sum())
        errors.append(f"Duplicate observation keys detected: {n_dup}")

    configs = set(zip(df["experiment"], df["seed"], df["attack_type"], df["budget"]))
    expected_configs = {
        (e, s, a, b)
        for e in EXPECTED_EXPERIMENTS
        for s in EXPECTED_SEEDS
        for a in EXPECTED_ATTACKS
        for b in EXPECTED_BUDGETS
    }
    missing_cfg = expected_configs - configs
    if missing_cfg:
        errors.append(f"Missing {len(missing_cfg)} configurations (e.g. {sorted(missing_cfg)[:3]}).")

    counts = df.groupby(["experiment", "seed", "attack_type", "budget"]).size()
    bad_counts = counts[counts != expected_rows_per_config]
    if len(bad_counts) > 0:
        errors.append(f"Unexpected per-config row counts: {bad_counts.to_dict()}")

    # 3. Finite features & arithmetic identities (fixing Issue #03)
    for col in FEATURE_COLS:
        if not np.isfinite(df[col].to_numpy(dtype=np.float64)).all():
            errors.append(f"Non-finite values in feature '{col}'.")

    fwd = df["fwd_packets"].to_numpy(dtype=np.float64)
    bwd = df["bwd_packets"].to_numpy(dtype=np.float64)
    dur = np.clip(df["flow_duration_s"].to_numpy(dtype=np.float64), 1e-6, None)
    tot = df["total_packets"].to_numpy(dtype=np.float64)
    rate = df["packet_rate"].to_numpy(dtype=np.float64)
    ratio = df["fwd_bwd_pkt_ratio"].to_numpy(dtype=np.float64)

    tot_err = np.abs(tot - (fwd + bwd))
    rate_err = np.abs(rate - (tot / dur)) / np.maximum(1.0, np.abs(rate))
    ratio_err = np.abs(ratio - (fwd / (bwd + 1.0))) / np.maximum(1.0, np.abs(ratio))

    n_tot_bad = int((tot_err > 1e-3).sum())
    n_rate_bad = int((rate_err > 1e-3).sum())
    n_ratio_bad = int((ratio_err > 1e-3).sum())
    if n_tot_bad or n_rate_bad or n_ratio_bad:
        errors.append(
            f"Derived-feature arithmetic violations: total_packets={n_tot_bad}, "
            f"packet_rate={n_rate_bad}, fwd_bwd_pkt_ratio={n_ratio_bad}."
        )

    # 4. Budget accounting invariants
    att = df["attempted_queries"].to_numpy(dtype=np.int64)
    val = df["valid_count"].to_numpy(dtype=np.int64)
    inv = df["invalid_count"].to_numpy(dtype=np.int64)
    dep = df["deployed_queries"].to_numpy(dtype=np.int64)
    bud = df["budget"].to_numpy(dtype=np.int64)

    if (att != (val + inv)).any():
        errors.append("Accounting mismatch: attempted_queries != valid_count + invalid_count.")
    if (att > bud).any():
        errors.append("Budget overrun: attempted_queries > budget.")
    if (dep > val).any():
        errors.append("Deployed queries exceed valid perturbation count.")

    if errors:
        raise ValueError("; ".join(errors))

    return {
        "passed": True,
        "total_rows": int(len(df)),
        "total_configs": int(len(configs)),
        "identity_violations": {
            "total_packets": n_tot_bad,
            "packet_rate": n_rate_bad,
            "fwd_bwd_pkt_ratio": n_ratio_bad,
        },
        "budget_violations": 0,
        "duplicate_keys": 0,
    }
