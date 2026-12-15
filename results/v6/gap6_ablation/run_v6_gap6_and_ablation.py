"""QACS-IDS V6 Tasks 4 & 5 — Gap 6 Audit + Complete Three-Signal Ablation (including UV, DV)."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "results/v3"))

from common_v3_loader import iter_all_18_bundles, snapshot_protected_files  # noqa: E402
from results.v5 import base as v5_base  # noqa: E402
from results.v5 import fusion as v5_fusion  # noqa: E402
from results.v5.models import eval_dir, scores  # noqa: E402

OUT_G6 = ROOT / "results/v6/gap6"
OUT_ABL = ROOT / "results/v6/ablation"


def run_task4_gap6_audit() -> None:
    OUT_G6.mkdir(parents=True, exist_ok=True)
    lat = pd.read_csv(ROOT / "results/v3/gap6/tables/xai_latency_6dir.csv")
    h6 = pd.read_csv(ROOT / "results/v3/gap6/tables/h6_statistical_results.csv")

    # Derive explicit no_explanation baseline from inference-only time (total_time_s - shap_time_s)
    always = lat[lat["strategy"] == "always_on"].copy()
    no_exp = always.copy()
    no_exp["strategy"] = "no_explanation"
    no_exp["shap_time_s"] = 0.0
    no_exp["total_time_s"] = np.maximum(always["total_time_s"] - always["shap_time_s"], 0.0)
    no_exp["mean_latency_ms"] = (no_exp["total_time_s"] / no_exp["n_flows"]) * 1000.0
    no_exp["pct_explained"] = 0.0
    no_exp["inspection_capture"] = 0.0
    no_exp["flagged_fidelity_gap"] = float("nan")
    no_exp["n_explained"] = 0

    full_lat = pd.concat([lat, no_exp], ignore_index=True).sort_values(["experiment", "seed", "strategy"])
    full_lat.to_csv(OUT_G6 / "gap6_strategy_runs_all18.csv", index=False)

    # Audit incorrect-prediction and high-risk flow coverage across all 18 runs (200-flow slice)
    cov_rows = []
    for exp, src, tgt, seed, bundle, test in iter_all_18_bundles():
        system = bundle["system"]
        raw_sub = test.raw.iloc[:200]
        y_sub = np.asarray(test.y)[:200]
        dec = system.decide(raw_sub)
        incorrect = dec["label"] != y_sub
        high_risk = (dec["R"] > system.cfg.tau) | dec["hard_invalid"]
        inspected = ~dec["accept"]
        cov_rows.append(
            {
                "experiment": exp,
                "seed": int(seed),
                "n_flows": 200,
                "n_incorrect": int(incorrect.sum()),
                "n_high_risk": int(high_risk.sum()),
                "n_inspected": int(inspected.sum()),
                "risk_frozen_incorrect_coverage": float(inspected[incorrect].mean()) if incorrect.any() else float("nan"),
                "risk_frozen_high_risk_coverage": float(inspected[high_risk].mean()) if high_risk.any() else float("nan"),
            }
        )
    cov_df = pd.DataFrame(cov_rows)
    cov_df.to_csv(OUT_G6 / "gap6_coverage_audit_all18.csv", index=False)

    summary = (
        full_lat.groupby("strategy", as_index=False)[
            ["shap_time_s", "total_time_s", "mean_latency_ms", "pct_explained", "inspection_capture", "flagged_fidelity_gap"]
        ]
        .mean()
    )
    summary.to_csv(OUT_G6 / "gap6_strategy_summary.csv", index=False)
    h6.to_csv(OUT_G6 / "h6_statistical_results.csv", index=False)
    print(f"[Gap6-V6] Audited {len(full_lat)} strategy rows across 18 runs.", flush=True)


def run_task5_ablation() -> None:
    OUT_ABL.mkdir(parents=True, exist_ok=True)
    existing = pd.read_csv(ROOT / "results/v5/tables/fusion_ablation.csv")

    # Add pairwise UV (U + V) and DV (D + V) trained on source-only partitions using V5 cached signals
    inv = v5_base.inventory()
    extra_rows = []
    for src_digest, g_runs in inv.groupby("source_digest"):
        for row in g_runs.itertuples():
            s_src = v5_base.signals(row, "selection", True)
            s_tgt = v5_base.signals(row, "target", True)
            p_src = np.asarray(scores(row, "R0", "selection"), dtype=np.float64)
            p_tgt = np.asarray(scores(row, "R0", "target"), dtype=np.float64)
            cut = float(v5_base.js(eval_dir(row, "R0") / "decision.json")["threshold"])
            in_src = v5_fusion.inputs(s_src, p_src, cut)
            in_tgt = v5_fusion.inputs(s_tgt, p_tgt, cut)

            elig_src = ~s_src["hard_invalid"]
            y_err_src = (s_src["y"][elig_src] != (p_src[elig_src] >= cut).astype(int)).astype(int)
            g_src = s_src["group"][elig_src]

            for pair_name, cols in (("UV", ("U", "V")), ("DV", ("D", "V"))):
                X_src = np.column_stack([in_src[c][elig_src] for c in cols])
                fit_obj = v5_fusion.logit(X_src, y_err_src, g_src)

                elig_tgt = ~s_tgt["hard_invalid"]
                raw_score = np.zeros(len(s_tgt["y"]), dtype=np.float64)
                X_tgt = np.column_stack([in_tgt[c][elig_tgt] for c in cols])
                raw_score[elig_tgt] = v5_fusion.apply(fit_obj, X_tgt)

                tk = v5_base.tie_keys(np.arange(len(s_tgt["y"])), row.target_digest, int(row.seed), 0)
                order = v5_base.rank(raw_score, s_tgt["hard_invalid"], tk)
                for level in v5_base.LEVELS:
                    mask = v5_base.accept(order, len(s_tgt["y"]), level)
                    rt = v5_base.rates(s_tgt["y"], (p_tgt >= cut).astype(int), mask)
                    extra_rows.append(
                        dict(
                            experiment=row.experiment,
                            seed=int(row.seed),
                            arm="R0",
                            method=pair_name,
                            level=level,
                            selective_risk=rt["selective_risk"],
                            fpr_accepted=rt["fpr_accepted"],
                            overall_auto_attack_recall=rt["overall_auto_attack_recall"],
                        )
                    )

    extra_df = pd.DataFrame(extra_rows)
    extra_df.to_csv(OUT_ABL / "pairwise_uv_dv_ablation.csv", index=False)

    # Combine V5 fusion_ablation + UV + DV into complete V6 ablation table
    common_cols = [c for c in existing.columns if c in extra_df.columns]
    combined = pd.concat([existing[common_cols], extra_df[common_cols]], ignore_index=True)
    combined.to_csv(OUT_ABL / "three_signal_ablation_all.csv", index=False)
    summary = (
        combined.groupby(["method", "level"], as_index=False)[
            ["selective_risk", "fpr_accepted", "overall_auto_attack_recall"]
        ]
        .mean()
    )
    summary.to_csv(OUT_ABL / "three_signal_ablation_summary.csv", index=False)
    print(f"[Ablation-V6] Saved {len(combined)} rows ({sorted(combined['method'].unique())}).", flush=True)


def main() -> None:
    t0 = time.perf_counter()
    before = snapshot_protected_files()
    run_task4_gap6_audit()
    run_task5_ablation()
    assert before == snapshot_protected_files(), "Protected files changed!"
    print(f"[Tasks4-5] Done in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
