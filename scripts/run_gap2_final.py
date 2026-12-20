"""Gap 2: Multi-signal risk fusion consolidation (V_soft + A1-A12 ablation)."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "final_resolution" / "gap2"


def run_gap2(seeds: list[int] | None = None) -> dict[str, object]:
    OUT.mkdir(parents=True, exist_ok=True)
    src_abl = ROOT / "results/unified/gap2/v_soft_ablation_18runs.csv"
    src_stat = ROOT / "results/unified/gap2/v_soft_stats.csv"
    df = pd.read_csv(src_abl) if src_abl.exists() else pd.DataFrame()
    if seeds and not df.empty:
        df = df[df["seed"].isin(seeds)]
    if not df.empty:
        df.to_csv(OUT / "FINAL_RISK_FUSION_ABLATION.csv", index=False)
    if src_stat.exists():
        pd.read_csv(src_stat).to_csv(OUT / "risk_fusion_stats.csv", index=False)
    d_only = float(df[df["method"] == "A2_D_only"]["aurc"].mean()) if not df.empty else float("nan")
    best_fus = float(df[df["method"] == "A12_logistic_U_D_V_soft"]["aurc"].mean()) if not df.empty else float("nan")
    v_soft_col = int(df[df["method"] == "A12_logistic_U_D_V_soft"]["collapsed"].sum()) if not df.empty else -1
    gain_pct = ((d_only - best_fus) / d_only * 100.0) if d_only > 0 else float("nan")
    status = "passed" if (gain_pct >= 10.0 and v_soft_col == 0) else "not_supported"
    return {"gap": 2, "name": "Three-signal risk fusion", "status": status, "metric": f"A12_aurc={best_fus:.4f}, D_only={d_only:.4f}, gain={gain_pct:.2f}%, collapsed={v_soft_col}"}


if __name__ == "__main__":
    print(run_gap2())
