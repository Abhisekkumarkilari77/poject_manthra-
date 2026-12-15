"""Boundary 3: Separate invalid-input handling audit across 3 populations."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from results.v3.common_v3_loader import FEATURES_6, iter_all_18_bundles  # noqa: E402
from src.evaluation.cohort_evidence import sample_digest  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent

FIXED_CASES = pd.DataFrame(
    [
        [1, 2, 1, 3, 3, 1],    # valid control 1
        [0, 0, 0, 0, 0, 0],    # valid control 2 (boundary zero)
        [-1, 2, 1, 3, 3, 1],   # critical violation: negative duration
        [1, -1, 1, 3, 3, 1],   # critical violation: negative fwd_packets
        [1, 2, -1, 3, 3, 1],   # critical violation: negative bwd_packets
        [1, 2, 1, 3, -1, 1],   # soft-only violation: negative packet_rate
    ],
    columns=FEATURES_6,
    dtype=float,
)
EXPECTED_HARD = np.array([False, False, True, True, True, False], dtype=bool)
EXPECTED_SOFT_V = np.array([False, False, True, True, True, True], dtype=bool)


def build_invalid_input_audit(bundles=None) -> pd.DataFrame:
    rows = []
    iterator = bundles if bundles is not None else iter_all_18_bundles()

    for exp, src, tgt, seed, bundle, test in iterator:
        system = bundle["system"]
        x = test.raw
        y = np.asarray(test.y)
        dig = sample_digest(x, y)

        # Population 1: Unmodified target samples
        v_raw, hard_raw = system.val.score(x)
        n_total = int(len(x))
        n_nonfinite = int((~np.isfinite(x.to_numpy()).all(axis=1)).sum())
        n_hard = int(hard_raw.sum())
        n_soft_only = int(((v_raw > 0) & (~hard_raw)).sum())
        n_distinct_invalid = int(len(x.loc[hard_raw].astype("float64").round(6).drop_duplicates())) if n_hard > 0 else 0

        if n_hard > 0:
            dec_inv = system.decide(x.loc[hard_raw])
            inspected_inv = int((~dec_inv["accept"]).sum())
            missed_inv = n_hard - inspected_inv
            inv_rate = inspected_inv / n_hard
            reason = "defined"
        else:
            inspected_inv = 0
            missed_inv = 0
            inv_rate = np.nan
            reason = "zero_hard_invalid_rows_in_target_sample"

        rows.append({
            "population": "unmodified_target_sample",
            "experiment": exp,
            "seed": int(seed),
            "target": tgt,
            "input_digest": dig,
            "total_rows": n_total,
            "nonfinite_rows": n_nonfinite,
            "hard_invalid_rows": n_hard,
            "soft_only_rows": n_soft_only,
            "distinct_invalid_groups": n_distinct_invalid,
            "inspected_invalid_rows": inspected_inv,
            "missed_invalid_rows": missed_inv,
            "invalid_capture_rate": inv_rate,
            "denominator_status": reason,
        })

        # Population 2: Fixed software test cases (6 cases per model)
        dec_cases = system.decide(FIXED_CASES)
        hard_match = bool(np.array_equal(dec_cases["hard_invalid"], EXPECTED_HARD))
        v_match = bool(np.array_equal(dec_cases["V"] > 0, EXPECTED_SOFT_V))
        crit_inspected = int((~dec_cases["accept"][EXPECTED_HARD]).sum())
        crit_explained = int((dec_cases["explain"][EXPECTED_HARD]).sum())
        if not (hard_match and v_match and crit_inspected == 3 and crit_explained == 3):
            raise AssertionError(f"Software constraint test failed on {exp} s{seed}")

        rows.append({
            "population": "fixed_software_test_cases",
            "experiment": exp,
            "seed": int(seed),
            "target": tgt,
            "input_digest": "fixed_6_cases",
            "total_rows": 6,
            "nonfinite_rows": 0,
            "hard_invalid_rows": 3,
            "soft_only_rows": 1,
            "distinct_invalid_groups": 3,
            "inspected_invalid_rows": crit_inspected,
            "missed_invalid_rows": 3 - crit_inspected,
            "invalid_capture_rate": crit_inspected / 3.0,
            "denominator_status": "defined",
        })

    # Population 3: Original Gap 4 archive (14,400 rows, 0 invalid)
    h4 = pd.read_csv(ROOT / "results/v3/gap4/phase3/attack_flow_results.csv")
    for (exp, seed), g in h4.groupby(["experiment", "seed"]):
        n_inv = int((~g["perturbation_valid"]).sum())
        rows.append({
            "population": "gap4_v3_archive",
            "experiment": exp,
            "seed": int(seed),
            "target": "unsw" if exp == "E1" else "cic",
            "input_digest": "gap4_v3_14400_archive",
            "total_rows": int(len(g)),
            "nonfinite_rows": 0,
            "hard_invalid_rows": n_inv,
            "soft_only_rows": 0,
            "distinct_invalid_groups": 0,
            "inspected_invalid_rows": 0,
            "missed_invalid_rows": 0,
            "invalid_capture_rate": np.nan,
            "denominator_status": "zero_invalid_perturbations_under_source_bounds",
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "invalid_input_audit.csv", index=False)
    return df


if __name__ == "__main__":
    df = build_invalid_input_audit()
    print("Saved invalid_input_audit.csv:", len(df), "rows")
    print(df[df["hard_invalid_rows"] > 0][["population", "experiment", "seed", "hard_invalid_rows", "inspected_invalid_rows", "invalid_capture_rate"]].to_string(index=False))
