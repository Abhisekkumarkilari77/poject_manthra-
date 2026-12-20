"""Gap 3: Selective prediction consolidation (class-conditional & constrained)."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "final_resolution" / "gap3"


def run_gap3(seeds: list[int] | None = None) -> dict[str, object]:
    OUT.mkdir(parents=True, exist_ok=True)
    p = ROOT / "results/unified/gap3/selective_v_soft_18runs.csv"
    df = pd.read_csv(p) if p.exists() else pd.DataFrame()
    if seeds and not df.empty:
        df = df[df["seed"].isin(seeds)]
    if not df.empty:
        df.to_csv(OUT / "FINAL_SELECTIVE_PREDICTION_RESULTS.csv", index=False)
    p6_95 = df[(df["policy"] == "P6_class_cond_V_soft") & (df["target_coverage"] == 0.95)] if not df.empty else pd.DataFrame()
    fpr95 = float(p6_95["accepted_fpr"].mean()) if not p6_95.empty else float("nan")
    rec_loss = float(p6_95["auto_recall_loss"].max()) if not p6_95.empty else float("nan")
    status = "passed" if (fpr95 <= 0.15 and rec_loss <= 0.0) else "not_supported"
    return {"gap": 3, "name": "Selective prediction", "status": status, "metric": f"P6_95_mean_fpr={fpr95:.4f}, max_auto_recall_loss={rec_loss:.4f}"}


if __name__ == "__main__":
    print(run_gap3())
