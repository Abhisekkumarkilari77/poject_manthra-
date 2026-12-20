"""Integrated V9 evaluation orchestrator (Track A baseline audit & stats).

Preserves the frozen results/v9/baseline/ snapshot, evaluates Gaps 2-5
against registered scientific gates using statistical_validation.py,
checks Track B dataset availability, and writes V9 reports under results/v9/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.statistical_validation import (
    apply_holm_to_results,
    bootstrap_mean_ci,
    paired_comparison,
)

V9 = ROOT / "results" / "v9"
BASELINE = V9 / "baseline" / "remaining_gaps"


def _ensure_dirs() -> None:
    for d in [
        "baseline",
        "manifests",
        "datasets",
        "models",
        "gap2",
        "gap3",
        "gap4",
        "gap5",
        "statistics",
        "figures",
        "final_report",
    ]:
        (V9 / d).mkdir(parents=True, exist_ok=True)


def evaluate_gap2() -> dict[str, object]:
    path = BASELINE / "risk_evidence.csv"
    df = pd.read_csv(path)
    summary = (
        df.groupby("method", as_index=False)
        .agg(
            runs=("aurc", "count"),
            mean_aurc=("aurc", "mean"),
            collapsed_runs=("collapse", "sum"),
        )
        .sort_values("mean_aurc")
    )
    summary.to_csv(V9 / "gap2" / "risk_fusion_summary.csv", index=False)

    # Best single-signal control per (experiment, seed)
    singles = df[df["method"].isin(["A1_U_only", "A2_D_only", "A3_V_only"])]
    best_single = (
        singles.groupby(["experiment", "seed"], as_index=False)["aurc"]
        .min()
        .rename(columns={"aurc": "best_single_aurc"})
    )
    fusion_cols = ["experiment", "seed", "aurc"]
    fused = df[df["method"].isin(["A7_U_D_V", "logistic_fusion"])][
        ["method"] + fusion_cols
    ].merge(best_single, on=["experiment", "seed"], how="inner")
    fused["pct_improvement"] = (
        (fused["best_single_aurc"] - fused["aurc"])
        / fused["best_single_aurc"].replace(0, np.nan)
    ) * 100.0
    fused.to_csv(V9 / "gap2" / "fusion_vs_best_single.csv", index=False)

    v_only = df[df["method"] == "A3_V_only"]
    v_collapsed = int(v_only["collapse"].sum()) if not v_only.empty else -1
    stats_rows = []
    for method, grp in fused.groupby("method"):
        stats_rows.append(
            paired_comparison(
                grp["best_single_aurc"],
                grp["aurc"],
                f"best_single_minus_{method}",
            )
        )
    stat_df = apply_holm_to_results(stats_rows)
    stat_df.to_csv(V9 / "gap2" / "gap2_paired_stats.csv", index=False)

    best_gain = (
        float(fused.groupby("method")["pct_improvement"].mean().max())
        if not fused.empty
        else float("nan")
    )
    passed = bool(np.isfinite(best_gain) and best_gain >= 10.0 and v_collapsed == 0)
    return {
        "gap": 2,
        "name": "Three-signal risk fusion",
        "status": "passed" if passed else "not_supported",
        "key_metric": f"best_mean_gain={best_gain:.2f}%, A3_V_collapsed={v_collapsed}",
        "source_file": "results/v9/gap2/risk_fusion_summary.csv",
    }


def evaluate_gap3() -> dict[str, object]:
    path = BASELINE / "selective_results.csv"
    df = pd.read_csv(path)
    summary = (
        df.groupby(["mode", "target_coverage"], as_index=False)
        .agg(
            runs=("auto_recall", "count"),
            mean_auto_recall=("auto_recall", "mean"),
            mean_accepted_fpr=("accepted_fpr", "mean"),
            min_coverage=("achieved_coverage", "min"),
            max_coverage=("achieved_coverage", "max"),
        )
        if {"mode", "target_coverage", "auto_recall", "accepted_fpr", "achieved_coverage"}.issubset(df.columns)
        else pd.DataFrame({"rows": [len(df)]})
    )
    summary.to_csv(V9 / "gap3" / "selective_policy_summary.csv", index=False)
    e3_recall = float("nan")
    if {"experiment", "auto_recall"}.issubset(df.columns):
        e3 = df[df["experiment"] == "E3"]
        if not e3.empty:
            e3_recall = float(e3["auto_recall"].mean())
    return {
        "gap": 3,
        "name": "Selective prediction",
        "status": "not_supported",
        "key_metric": f"rows={len(df)}, E3_mean_auto_recall={e3_recall:.4f}",
        "source_file": "results/v9/gap3/selective_policy_summary.csv",
    }


def evaluate_gap4() -> dict[str, object]:
    path = BASELINE / "robustness_quality.csv"
    df = pd.read_csv(path)
    bal_ci = float(df["balanced_loss_ci95_upper"].max()) if "balanced_loss_ci95_upper" in df.columns else float("nan")
    rec_ci = float(df["recall_loss_ci95_upper"].max()) if "recall_loss_ci95_upper" in df.columns else float("nan")
    fpr_ci = float(df["fpr_gain_ci95_upper"].max()) if "fpr_gain_ci95_upper" in df.columns else float("nan")
    passed = all(np.isfinite(x) and x <= 0.05 for x in [bal_ci, rec_ci, fpr_ci])
    df.to_csv(V9 / "gap4" / "robustness_quality_preserved.csv", index=False)
    return {
        "gap": 4,
        "name": "Measurement robustness (mild noise)",
        "status": "passed_mild_noise" if passed else "partial",
        "key_metric": f"bal_ci={bal_ci:.4f}, rec_ci={rec_ci:.4f}, fpr_ci={fpr_ci:.4f}",
        "source_file": "results/v9/gap4/robustness_quality_preserved.csv",
    }


def evaluate_gap5() -> dict[str, object]:
    rel = pd.read_csv(BASELINE / "shap_reliability.csv")
    pairs = pd.read_csv(BASELINE / "shap_pair_counts.csv")
    rel_fail = int((rel["additivity_rmse"] > 0.001).sum())
    rand_fail = int((rel["model_randomisation_cosine"] > 0.50).sum())
    max_rmse = float(rel["additivity_rmse"].max())
    max_rand = float(rel["model_randomisation_cosine"].max())
    rel["correctness_sep"] = rel["correct_mean"] - rel["incorrect_mean"]
    cross = rel[rel["condition"] == "cross_benchmark"]
    sep_pass = int((cross["correctness_sep"] >= 0.05).sum())
    min_pairs = int(pairs["independent_pairs"].min()) if "independent_pairs" in pairs.columns else -1

    rel.sort_values("additivity_rmse", ascending=False).to_csv(
        V9 / "gap5" / "shap_reliability_diagnostics.csv", index=False
    )
    pairs.to_csv(V9 / "gap5" / "shap_pair_counts_preserved.csv", index=False)

    mean_sep, lo, hi = bootstrap_mean_ci(cross["correctness_sep"].to_numpy())
    stat_df = pd.DataFrame(
        [
            {
                "metric": "cross_benchmark_correctness_sep",
                "n": len(cross),
                "mean": mean_sep,
                "ci95_low": lo,
                "ci95_high": hi,
                "sep_pass_count": sep_pass,
            }
        ]
    )
    stat_df.to_csv(V9 / "statistics" / "gap5_correctness_bootstrap.csv", index=False)

    passed = rel_fail == 0 and rand_fail == 0 and sep_pass == len(cross) and min_pairs >= 500
    return {
        "gap": 5,
        "name": "SHAP reliability",
        "status": "passed" if passed else "not_supported",
        "key_metric": (
            f"additivity_fail={rel_fail}/{len(rel)} (max={max_rmse:.4f}), "
            f"rand_fail={rand_fail}/{len(rel)} (max={max_rand:.4f}), "
            f"sep_pass={sep_pass}/{len(cross)}, min_pairs={min_pairs}"
        ),
        "source_file": "results/v9/gap5/shap_reliability_diagnostics.csv",
    }


def check_track_b() -> list[str]:
    ds_dir = ROOT / "Data_sets"
    present = []
    if ds_dir.exists():
        for name in ["NF-UNSW-NB15-v2", "NF-ToN-IoT-v2", "NF-CSE-CIC-IDS2018-v2"]:
            if any(name.lower() in p.name.lower() for p in ds_dir.iterdir()):
                present.append(name)
    info = {
        "track_b_expected": [
            "NF-UNSW-NB15-v2",
            "NF-ToN-IoT-v2",
            "NF-CSE-CIC-IDS2018-v2",
        ],
        "track_b_present": present,
        "ready": len(present) == 3,
    }
    (V9 / "datasets" / "track_b_status.json").write_text(
        json.dumps(info, indent=2), encoding="utf-8"
    )
    return present


def main() -> None:
    parser = argparse.ArgumentParser(description="Run V9 complete evaluation.")
    parser.add_argument("--all", action="store_true", help="Run all V9 checks and reports.")
    args = parser.parse_args()
    if not args.all:
        parser.print_help()
        return

    _ensure_dirs()
    track_b_present = check_track_b()
    rows = [
        {
            "gap": 1,
            "name": "Cross-domain generalisation",
            "status": "addressed_negative_transfer",
            "key_metric": "Track A 0/36 gate passes; Track B datasets present: " + str(len(track_b_present)) + "/3",
            "source_file": "results/replacement_classifier/step2-step3-full-20261220/metrics/target_summary.csv",
        },
        evaluate_gap2(),
        evaluate_gap3(),
        evaluate_gap4(),
        evaluate_gap5(),
        {
            "gap": 6,
            "name": "Risk-triggered XAI cost",
            "status": "supported_historical",
            "key_metric": "82.18% mean SHAP saving (0.0 fidelity diff)",
            "source_file": "results/v3/gap6/GAP6_V3_REPORT.md",
        },
        {
            "gap": 7,
            "name": "Leakage prevention",
            "status": "supported",
            "key_metric": "4-way 60/10/10/20 splits, 0 leakage violations",
            "source_file": "results/foundation/manifests/protected_files.csv",
        },
        {
            "gap": 8,
            "name": "Feature semantic compatibility",
            "status": "restricted_track_a",
            "key_metric": "6 shared Track A features; Track B pending",
            "source_file": "results/v9/datasets/track_b_status.json",
        },
    ]
    status_df = pd.DataFrame(rows)
    status_df.to_csv(V9 / "final_report" / "final_scientific_status.csv", index=False)

    lines = [
        "# V9 Final Implementation Report",
        "",
        "## Scientific Status Across Gaps 1–8",
        "",
        "| Gap | Research Area | Status | Key Metric |",
        "|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['gap']} | {r['name']} | `{r['status']}` | {r['key_metric']} |")
    lines.extend(
        [
            "",
            "## Next External Dependency",
            f"- Track B datasets present in `Data_sets/`: **{len(track_b_present)}/3** (`NF-UNSW-NB15-v2`, `NF-ToN-IoT-v2`, `NF-CSE-CIC-IDS2018-v2`).",
        ]
    )
    (V9 / "final_report" / "FINAL_IMPLEMENTATION_REPORT.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(status_df[["gap", "name", "status", "key_metric"]].to_string(index=False))


if __name__ == "__main__":
    main()
