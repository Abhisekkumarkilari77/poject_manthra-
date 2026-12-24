"""Gap 1: Cross-benchmark generalisation consolidation (E1-E6, seeds 11/22/42)."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "final_resolution" / "gap1"


def run_gap1(seeds: list[int] | None = None) -> dict[str, object]:
    OUT.mkdir(parents=True, exist_ok=True)
    rf_p = ROOT / "results/v3/gap1/tables/gap1_6dir_summary.csv"
    rc_p = ROOT / "results/replacement_classifier/step2-step3-full-20261220/metrics/target_summary.csv"
    rf_df = pd.read_csv(rf_p) if rf_p.exists() else pd.DataFrame()
    rc_df = pd.read_csv(rc_p) if rc_p.exists() else pd.DataFrame()
    if not rf_df.empty:
        rf_df.to_csv(OUT / "rf_6dir_summary.csv", index=False)
    if not rc_df.empty:
        rc_df.to_csv(OUT / "FINAL_CLASSIFIER_COMPARISON.csv", index=False)
    passes = int(rc_df["gate_passes"].sum()) if "gate_passes" in rc_df.columns else 0
    evals = int(rc_df["gate_evaluations"].sum()) if "gate_evaluations" in rc_df.columns else 0
    status = "passed" if (evals > 0 and passes == evals) else "not_supported"
    return {"gap": 1, "name": "Cross-benchmark generalisation", "status": status, "metric": f"gate_passes={passes}/{evals}"}


if __name__ == "__main__":
    print(run_gap1())
