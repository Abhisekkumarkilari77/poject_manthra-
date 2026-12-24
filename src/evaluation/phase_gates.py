"""Apply the Gap 4 and Gap 6 results of scripts/run_phase_4_6.py to a completion matrix."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

PHASE_46 = Path(__file__).resolve().parents[2] / "results" / "phase_4_6"


def apply_phase_46(matrix: pd.DataFrame, folder: Path = PHASE_46) -> pd.DataFrame:
    """Replace rows 4 and 6 with the newer frozen-model results, when those gate files exist."""
    paths = [folder / "gap4_gate.json", folder / "gap6_gate.json"]
    if not all(p.exists() for p in paths):
        return matrix
    g4, g6 = (json.loads(p.read_text(encoding="utf-8")) for p in paths)
    out = matrix.copy()

    def put(gap, status, evidence):
        out.loc[out.gap == gap, ["status", "evidence"]] = [status, evidence]

    if g4["status"] != "blocked":
        by = g4["passing_by_condition"]
        if g4["status"] == "filled":
            status = "FILLED"
        else:  # the registered condition is duration noise; anything less than all 18 is a failure
            status = "PARTIALLY FILLED" if by["small_noise"] == 18 else "FAILED"
        put(4, status,
            f"18 frozen CSV models within 5 points: duration noise {by['small_noise']}/18, packet noise "
            f"{by['packet_noise']}/18, combined {by['combined_noise']}/18; clean attack recall >=50% in "
            f"{g4['runs_with_useful_clean_recall']}/18.")
    if g6["status"] == "filled":
        put(6, "FILLED",
            f"18 frozen CSV models: every run saves >=10% (minimum {g6['minimum_total_saving']:.1%}, mean "
            f"{g6['mean_total_saving']:.1%}) with identical SHAP values, using reuse and a source-recalibrated "
            "trigger. Other architectures not re-run.")
    return out
