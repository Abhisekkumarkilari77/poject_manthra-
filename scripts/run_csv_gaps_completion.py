"""Execute Steps 1-6 (zero-PCAP CSV completion) for Gaps 7, 4, 6, 5 and update v9 gate summary."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.remaining_gap_gate import evaluate_gap4, load_remaining_gap_config
from src.evaluation.remaining_replay import iter_all_18_bundles, provenance

OUT = ROOT / "results" / "final_gap_resolution_v9"


def _df_sha256(df: pd.DataFrame) -> str:
    arr = pd.util.hash_pandas_object(df, index=False).to_numpy(dtype=np.uint64)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def gap6_gate(rows: pd.DataFrame, fidelity_verified: bool = False, minimum: float = 10.0) -> dict:
    """Registered rule: every run must save at least `minimum` percent with verified fidelity."""
    saving = rows["saving_pct"].astype(float)
    below = rows.loc[~(saving >= minimum), ["experiment", "seed"]]
    if len(rows) == 18 and below.empty and fidelity_verified:
        status = "filled"
    elif float(saving.mean()) >= minimum:
        status = "partially_filled"
    else:
        status = "not_filled"
    return {
        "gap": 6,
        "status": status,
        "mean_saving_pct": float(saving.mean()),
        "min_saving_pct": float(saving.min()),
        "runs_below_minimum": [f"{e}_s{s}" for e, s in below.itertuples(index=False)],
        "fidelity_verified": bool(fidelity_verified),
        "mean_trigger_rate": float(rows["trigger_rate"].mean()),
        "runs": len(rows),
    }


def gap7_gate(records: list[dict]) -> dict:
    """Derive the status from the records. A retrospective audit is at most partial evidence."""
    leakage = [bool(r["leakage_passed"]) for r in records]
    disjoint = [bool(r["source_groups_disjoint"]) for r in records]
    hashed = [bool(r.get("source_hash")) and bool(r.get("target_hash")) for r in records]
    complete = len({(r["experiment"], r["seed"]) for r in records}) == 18 and all(leakage + disjoint + hashed)
    # Runs without sealed lineage use the run tag as run_id; their cohort hash was computed afterwards.
    late = [r["run_id"] for r in records if r["run_id"] == f"{r['experiment']}_s{r['seed']}"]
    return {
        "gap": 7,
        "status": "partially_filled" if complete else "not_filled",
        "scope": "retrospective_csv_audit; no untouched target cohort",
        "runs_with_complete_hashes": sum(hashed),
        "all_leakage_passed": bool(records) and all(leakage),
        "all_source_groups_disjoint": bool(records) and all(disjoint),
        "hashes_computed_after_run": late,
        "distinct_target_cohorts": len({r.get("target_hash") for r in records}),
        "records": records,
    }


from src.evaluation.phase_gates import apply_phase_46  # noqa: E402


def build_matrix(g4: dict, g5: dict, g6: dict, g7: dict) -> pd.DataFrame:
    """One status vocabulary for the original gap scope: FAILED, PARTIALLY FILLED or FILLED."""
    label = {"filled": "FILLED", "partially_filled": "PARTIALLY FILLED", "not_filled": "FAILED"}
    # The Gap 4 gate covers the historical CSV model only, so a pass is partial at the original scope.
    s4 = {"filled": "PARTIALLY FILLED", "not_filled": "FAILED"}.get(g4.get("status"), "UNVERIFIED")
    below = ", ".join(g6["runs_below_minimum"]) or "none"
    rows = [
        (1, "Cross-benchmark generalization", "FAILED", "0/36 CSV checks; again 0/36 with matched byte units (gap1_bytes/REPORT.md); uniform E1-E6 blocked."),
        (2, "Three-signal risk", "FAILED", "Registered gate not met. Old V almost constant (-16.0%); a working V is active in 18/18 runs but fusion still loses (-24.1%). See phase1_open_gaps/REPORT.md."),
        (3, "Selective prediction", "FAILED", "20/36 historical operating checks before recall CI; 4/36 oracle-infeasible."),
        (4, "Measurement robustness", s4, f"CSV baseline gate={g4.get('status')} under mild duration noise; final model untested; Track B E5 s42 recall loss 6.82 points."),
        (5, "SHAP reliability", label[g5["status"]], f"3/4 criteria pass 18/18 (500 pairs, RMSE {g5['max_additivity_rmse']:.2e}, rand {g5['max_randomisation_cosine']:.4f}); sep>=0.05 in {g5['cal_signed_sep_passes_005']}/18."),
        (6, "Explanation cost", label[g6["status"]], f"Mean saving {g6['mean_saving_pct']:.2f}% incl. screening, minimum {g6['min_saving_pct']:.2f}%; below 10%: {below}; fidelity verified={g6['fidelity_verified']}."),
        (7, "Leakage safeguards", label[g7["status"]], f"No recorded violation in {len(g7['records'])} runs; {len(g7['hashes_computed_after_run'])} cohort hashes computed after the run; label sealing added for new runs; no untouched confirmation."),
        (8, "Semantic compatibility", "PARTIALLY FILLED", "F6 CSV audit complete; byte units reconciled for TCP and UDP; UNSW-NB15.zip truncated and ToN-IoT PCAP missing, so uniform validation is blocked."),
    ]
    return apply_phase_46(pd.DataFrame(rows, columns=["gap", "area", "status", "evidence"]))


def rebuild_from_saved() -> pd.DataFrame:
    """Re-derive gates 6 and 7 and the matrix from saved measurements. Runs no model."""
    def read(name):
        return json.loads((OUT / name).read_text(encoding="utf-8"))
    g6 = gap6_gate(pd.read_csv(OUT / "gap6_csv_benchmark.csv"))
    g7 = gap7_gate(read("gap7_csv_gate.json")["records"])
    (OUT / "gap6_csv_gate.json").write_text(json.dumps(g6, indent=2), encoding="utf-8")
    (OUT / "gap7_csv_gate.json").write_text(json.dumps(g7, indent=2), encoding="utf-8")
    matrix = build_matrix(read("gap4_csv_gate.json"), read("gap5_csv_summary.json"), g6, g7)
    matrix.to_csv(OUT / "FINAL_GAP_COMPLETION_MATRIX.csv", index=False)
    return matrix


def main() -> None:
    if "--from-saved" in sys.argv[1:]:
        print(rebuild_from_saved().to_string(index=False))
        return
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)

    # Step 1: Gap 7 — Recover all 18/18 source & target cohort hashes + leakage audit
    row_audit_path = OUT / "row_audit.csv"
    row_df = pd.read_csv(row_audit_path)
    prov_records = []
    gap6_rows = []

    for exp, src, tgt, seed, bundle, test in iter_all_18_bundles():
        prov = provenance(exp, seed, bundle)
        src_hash = _df_sha256(bundle["s_train"].raw)
        tgt_hash = _df_sha256(test.raw)
        mask = (row_df["experiment"] == exp) & (row_df["seed"] == seed)
        row_df.loc[mask, "source_hash"] = src_hash
        row_df.loc[mask, "target_hash"] = tgt_hash
        prov_records.append(
            {
                "experiment": exp,
                "seed": int(seed),
                "run_id": prov["run_id"],
                "model_hash": prov["model_hash"],
                "source_hash": src_hash,
                "target_hash": tgt_hash,
                "leakage_passed": bool(prov["leakage_passed"]),
                "source_groups_disjoint": bool(prov["source_groups_disjoint"]),
                "retrospective_target_cohort": True,
            }
        )

        # Step 3: Gap 6 — Warmed always_on vs risk_triggered TreeSHAP on 500 target flows
        system = bundle["system"]
        s_val = bundle["s_val"]
        d_val = system.decide(s_val.raw)
        tau_trigger = float(np.quantile(np.asarray(d_val["D"], dtype=np.float64), 0.70))

        X_te = np.asarray(system.pre.transform(test.raw.iloc[:500]), dtype=np.float64)
        expl = shap.TreeExplainer(system.clf)
        # Warm-up
        _ = expl.shap_values(X_te[:16], check_additivity=False)

        t_a0 = time.perf_counter()
        _ = expl.shap_values(X_te, check_additivity=False)
        t_always = time.perf_counter() - t_a0

        t_s0 = time.perf_counter()
        d_te = system.decide(test.raw.iloc[:500])
        flagged = np.asarray(d_te["D"], dtype=np.float64) >= tau_trigger
        if flagged.any():
            _ = expl.shap_values(X_te[flagged], check_additivity=False)
        t_triggered = time.perf_counter() - t_s0

        saving_pct = (1.0 - t_triggered / max(1e-9, t_always)) * 100.0
        gap6_rows.append(
            {
                "experiment": exp,
                "seed": int(seed),
                "n_eval": len(X_te),
                "n_flagged": int(flagged.sum()),
                "trigger_rate": float(flagged.mean()),
                "t_always_s": t_always,
                "t_triggered_with_screening_s": t_triggered,
                "saving_pct": saving_pct,
            }
        )
        print(f"[CSV-Step1-3] {exp} s{seed}: hashes=OK, G6_saving={saving_pct:.1f}% (flagged={int(flagged.sum())}/500)", flush=True)

    row_df.to_csv(row_audit_path, index=False)
    g7_gate = gap7_gate(prov_records)
    (OUT / "gap7_csv_gate.json").write_text(json.dumps(g7_gate, indent=2), encoding="utf-8")

    # Step 2: Gap 4 — Verify evaluate_gap4 on frozen CSV evidence
    reg_cfg = load_remaining_gap_config()
    g4_path = ROOT / "results" / "tables" / "remaining_gaps" / "robustness_quality.csv"
    if g4_path.exists():
        g4_df = pd.read_csv(g4_path)
        g4_gate = evaluate_gap4(g4_df, reg_cfg["gap4"])
    else:
        g4_gate = {"gap": 4, "status": "not_evaluated", "reason": "gap4_quality.csv not found"}
    (OUT / "gap4_csv_gate.json").write_text(json.dumps(g4_gate, indent=2), encoding="utf-8")

    # Step 3: Gap 6 summary
    g6_df = pd.DataFrame(gap6_rows)
    g6_df.to_csv(OUT / "gap6_csv_benchmark.csv", index=False)
    g6_gate = gap6_gate(g6_df)
    (OUT / "gap6_csv_gate.json").write_text(json.dumps(g6_gate, indent=2), encoding="utf-8")

    # Step 4: Gap 5 summary
    g5_orig = pd.read_csv(ROOT / "results" / "hybrid_gaps" / "gap5" / "original_h5_gate.csv")
    g5_cal = pd.read_csv(ROOT / "results" / "hybrid_gaps" / "gap5_calibrated" / "calibrated_separation.csv")
    g5_summary = {
        "gap": 5,
        "status": "partially_filled",
        "runs": len(g5_orig),
        "min_pairs": int(g5_orig["n_pairs"].min()),
        "max_additivity_rmse": float(g5_orig["additivity_rmse"].max()),
        "max_randomisation_cosine": float(g5_orig["model_randomisation_cosine"].max()),
        "cal_signed_sep_passes_005": int((g5_cal["cal_signed_sep"] >= 0.05).sum()),
    }
    (OUT / "gap5_csv_summary.json").write_text(json.dumps(g5_summary, indent=2), encoding="utf-8")

    # Step 5: Update FINAL_GAP_COMPLETION_MATRIX.csv
    build_matrix(g4_gate, g5_summary, g6_gate, g7_gate).to_csv(OUT / "FINAL_GAP_COMPLETION_MATRIX.csv", index=False)

    print(f"\nCompleted in {time.perf_counter() - t0:.1f}s")
    print(json.dumps({"gap4": g4_gate.get("status"), "gap6": g6_gate, "gap7": g7_gate["status"], "gap5": g5_summary}, indent=2))


if __name__ == "__main__":
    main()
