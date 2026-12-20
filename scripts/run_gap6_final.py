"""Gap 6: Risk-triggered explainability efficiency consolidation."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "final_resolution" / "gap6"


def run_gap6(seeds: list[int] | None = None) -> dict[str, object]:
    OUT.mkdir(parents=True, exist_ok=True)
    p = ROOT / "results/v3/gap6/tables/h6_statistical_results.csv"
    df = pd.read_csv(p) if p.exists() else pd.DataFrame()
    if not df.empty:
        df.to_csv(OUT / "FINAL_XAI_EFFICIENCY_RESULTS.csv", index=False)
    row = df[df["strategy"] == "risk_triggered_frozen"].iloc[0]
    ok = bool(row["meets_10pct_all_runs"]) and float(row["max_abs_fidelity_diff"]) == 0.0 and float(row["p_holm_run18"]) < 0.05
    return {"gap": 6, "name": "Risk-triggered XAI cost", "status": "passed" if ok else "not_supported", "metric": f"shap_saving={float(row['mean_shap_saving_pct']):.2f}%, fid_diff={float(row['max_abs_fidelity_diff']):.4f}, p_holm={float(row['p_holm_run18']):.3e}"}


if __name__ == "__main__":
    print(run_gap6())
