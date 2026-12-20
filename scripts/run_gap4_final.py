"""Gap 4: Robustness validation preservation (mild noise + paired CI)."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "final_resolution" / "gap4"


def run_gap4(seeds: list[int] | None = None) -> dict[str, object]:
    OUT.mkdir(parents=True, exist_ok=True)
    p = ROOT / "results/tables/remaining_gaps/robustness_quality.csv"
    df = pd.read_csv(p) if p.exists() else pd.DataFrame()
    if seeds and not df.empty and "seed" in df.columns:
        df = df[df["seed"].isin(seeds)]
    if not df.empty:
        df.to_csv(OUT / "FINAL_ROBUSTNESS_RESULTS.csv", index=False)
    b = float(df["balanced_loss_ci95_upper"].max()) if not df.empty else float("nan")
    r = float(df["recall_loss_ci95_upper"].max()) if not df.empty else float("nan")
    f = float(df["fpr_gain_ci95_upper"].max()) if not df.empty else float("nan")
    ok = all(x <= 0.05 for x in (b, r, f))
    return {"gap": 4, "name": "Robustness (mild noise)", "status": "passed" if ok else "not_supported", "metric": f"bal_ci={b:.4f}, rec_ci={r:.4f}, fpr_ci={f:.4f}"}


if __name__ == "__main__":
    print(run_gap4())
