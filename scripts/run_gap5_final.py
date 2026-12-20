"""Gap 5: SHAP stability & path-dependent additivity consolidation."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "final_resolution" / "gap5"


def run_gap5(seeds: list[int] | None = None) -> dict[str, object]:
    OUT.mkdir(parents=True, exist_ok=True)
    p_path = ROOT / "results/unified/gap5/path_dependent_shap_18runs.csv"
    p_rel = ROOT / "results/tables/remaining_gaps/shap_reliability.csv"
    p_pairs = ROOT / "results/tables/remaining_gaps/shap_pair_counts.csv"
    df_path = pd.read_csv(p_path) if p_path.exists() else pd.DataFrame()
    df_rel = pd.read_csv(p_rel) if p_rel.exists() else pd.DataFrame()
    df_pairs = pd.read_csv(p_pairs) if p_pairs.exists() else pd.DataFrame()
    if not df_path.empty:
        df_path.to_csv(OUT / "path_dependent_shap_18runs.csv", index=False)
    if not df_rel.empty:
        df_rel.to_csv(OUT / "FINAL_SHAP_STABILITY_RESULTS.csv", index=False)
    max_path_rmse = float(df_path["additivity_rmse"].max()) if not df_path.empty else float("nan")
    min_pairs = int(df_pairs["independent_pairs"].min()) if not df_pairs.empty else 0
    ok = (max_path_rmse <= 0.001) and (min_pairs >= 500)
    return {"gap": 5, "name": "SHAP explanation stability", "status": "passed" if ok else "not_supported", "metric": f"path_dep_max_rmse={max_path_rmse:.2e}, min_pairs={min_pairs}/500"}


if __name__ == "__main__":
    print(run_gap5())
