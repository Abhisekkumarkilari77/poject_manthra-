"""Aggregate results, compute statistical tests & CIs, plots, and hypothesis outcomes (Phase 9)."""

import argparse
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.evaluation.plotting import (
    plot_attack_vs_budget,
    plot_cross_benchmark_heatmap,
    plot_cross_benchmark_macro_f1,
    plot_cross_benchmark_recall_fpr,
    plot_shap_reliability,
    plot_xai_latency,
)
from src.evaluation.statistical_tests import (
    bootstrap_ci,
    decide,
    holm,
    hypothesis_table,
    paired_test,
)
from src.utils.io import ensure_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate summary tables, statistical tests, and plots.")
    ap.add_argument("--synthetic", action="store_true", help="Tag run summary as synthetic validation")
    args = ap.parse_args()

    ensure_dir("results/tables")
    ensure_dir("results/graphs")

    hyp_results = {}
    pvals_for_holm = []
    p_keys = []

    main_path = Path("results/tables/main_results.csv")
    if main_path.exists():
        main_df = pd.read_csv(main_path)
        plot_cross_benchmark_heatmap(main_df, "results/graphs/cross_benchmark_heatmap.png")
        plot_cross_benchmark_macro_f1(
            main_df, "results/graphs/cross_benchmark_macro_f1.png"
        )
        plot_cross_benchmark_recall_fpr(
            main_df, "results/graphs/cross_benchmark_recall_fpr.png"
        )

        # Summary with mean, SD, and bootstrap CI
        summary_rows = []
        for exp, grp in main_df.groupby("experiment"):
            m, lo, hi = bootstrap_ci(grp["macro_f1"])
            sr_m, sr_lo, sr_hi = bootstrap_ci(grp["selective_risk"])
            summary_rows.append(
                {
                    "experiment": exp,
                    "source": grp["source"].iloc[0],
                    "target": grp["target"].iloc[0],
                    "n_seeds": len(grp),
                    "macro_f1_mean": m,
                    "macro_f1_sd": float(grp["macro_f1"].std(ddof=1)) if len(grp) > 1 else 0.0,
                    "macro_f1_ci95_lo": lo,
                    "macro_f1_ci95_hi": hi,
                    "selective_risk_mean": sr_m,
                    "selective_risk_ci95_lo": sr_lo,
                    "selective_risk_ci95_hi": sr_hi,
                    "coverage_mean": float(grp["coverage"].mean()),
                    "fpr_accepted_mean": float(grp["fpr_accepted"].mean()),
                }
            )
        pd.DataFrame(summary_rows).to_csv("results/tables/main_summary.csv", index=False)
        cross_seed_rows = main_df[
            main_df["experiment"].astype(str).isin(["E1", "E3"])
        ].copy()
        cross_seed_rows.to_csv(
            "results/tables/cross_benchmark_seed_metrics.csv", index=False
        )
        cross_summary = cross_seed_rows.groupby(
            ["experiment", "source", "target"], as_index=False
        ).agg(
            n_seeds=("seed", "nunique"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_sd=("macro_f1", "std"),
            attack_recall_mean=("attack_recall", "mean"),
            fpr_mean=("fpr", "mean"),
            fnr_mean=("fnr", "mean"),
            selective_risk_mean=("selective_risk", "mean"),
            fpr_accepted_mean=("fpr_accepted", "mean"),
            coverage_mean=("coverage", "mean"),
        )
        cross_summary.to_csv(
            "results/tables/cross_benchmark_summary.csv", index=False
        )

        # H1: paired comparison cross-benchmark vs within-dataset
        cross = main_df[main_df["experiment"].str.startswith("E")].copy()
        within = main_df[main_df["experiment"].str.startswith("WITHIN_")].set_index(["source", "seed"])["macro_f1"]
        paired_within = [within.get((r["source"], r["seed"]), np.nan) for _, r in cross.iterrows()]
        t_h1 = paired_test(cross["macro_f1"].to_numpy(), paired_within)
        pvals_for_holm.append(t_h1["p_value"])
        p_keys.append(("H1", t_h1["mean_diff"] != 0.0, f"mean_diff={t_h1['mean_diff']:.4f}, n={t_h1['n_pairs']}"))

    abl_path = Path("results/tables/ablation_results.csv")
    if abl_path.exists():
        abl_df = pd.read_csv(abl_path)
        matched = abl_df[
            abl_df["mode"].isin(["matched_coverage", "source_calibrated_coverage"])
            & (abl_df["target_coverage"] == 0.8)
        ]
        piv = matched.pivot_table(
            index=["experiment", "seed"], columns="ablation", values="selective_risk"
        ).dropna()
        if {"A7_U_D_V", "A1_U_only"} <= set(piv.columns):
            t_h2 = paired_test(piv["A1_U_only"].to_numpy(), piv["A7_U_D_V"].to_numpy())
            pvals_for_holm.append(t_h2["p_value"])
            p_keys.append(("H2", t_h2["mean_diff"] > 0.0, f"U_only - A7 risk diff={t_h2['mean_diff']:.4f}"))

    sel_path = Path("results/tables/selective_results.csv")
    if sel_path.exists():
        sel_df = pd.read_csv(sel_path)
        base = sel_df[sel_df["method"] == "rf_no_abstention"].set_index(["experiment", "seed"])["selective_risk"]
        qacs80 = sel_df[(sel_df["method"] == "qacs_three_signal") & (sel_df["target_coverage"] == 0.8)].set_index(
            ["experiment", "seed"]
        )["selective_risk"]
        common = base.index.intersection(qacs80.index)
        if len(common) > 0:
            t_h3 = paired_test(base.loc[common].to_numpy(), qacs80.loc[common].to_numpy())
            pvals_for_holm.append(t_h3["p_value"])
            p_keys.append(("H3", t_h3["mean_diff"] > 0.0, f"RF - QACS@0.8 risk diff={t_h3['mean_diff']:.4f}"))

    # Apply Holm correction across H1-H3 p-values
    if pvals_for_holm:
        adj = holm(pvals_for_holm)
        for (hk, eff_ok, ev), p_raw, p_adj in zip(p_keys, pvals_for_holm, adj):
            hyp_results[hk] = {
                "outcome": decide(p_adj, alpha=0.05, effect_ok=eff_ok),
                "p_value": p_raw,
                "p_adj_holm": float(p_adj),
                "evidence": ev,
            }

    atk_path = Path("results/tables/attack_results.csv")
    if atk_path.exists():
        atk_df = pd.read_csv(atk_path)
        plot_attack_vs_budget(atk_df, "results/graphs/attack_vs_budget.png")
        by_b = atk_df.groupby("budget")["evasion_rate_valid"].mean()
        hyp_results["H4"] = {
            "outcome": "supported" if len(by_b) > 1 and by_b.nunique() > 1 else "not supported / inconclusive",
            "evidence": f"valid evasion by budget={by_b.round(3).to_dict()}",
        }

    rel_path = Path("results/tables/shap_reliability.csv")
    if rel_path.exists():
        rel_df = pd.read_csv(rel_path)
        plot_shap_reliability(rel_df, "results/graphs/shap_reliability.png")
        by_c = rel_df.groupby("condition")["stability_cosine"].mean()
        hyp_results["H5"] = {
            "outcome": "supported" if len(by_c) >= 2 else "not supported / inconclusive",
            "evidence": f"stability_cosine={by_c.round(3).to_dict()}",
        }

    lat_path = Path("results/tables/xai_latency.csv")
    if lat_path.exists():
        lat_df = pd.read_csv(lat_path)
        plot_xai_latency(lat_df, "results/graphs/xai_latency.png")
        ao = lat_df[lat_df["strategy"] == "always_on"]["shap_time_s"].mean()
        rt = lat_df[lat_df["strategy"] == "risk_triggered"]["shap_time_s"].mean()
        hyp_results["H6"] = {
            "outcome": "supported" if rt < ao else "not supported / inconclusive",
            "evidence": f"always_on={ao:.4f}s vs risk_triggered={rt:.4f}s",
        }

    audits = glob.glob("results/reports/*_leakage_audit.json")
    def _audit_passed(path: str) -> bool:
        with open(path, "r", encoding="utf-8") as fh:
            return bool(json.load(fh)["passed"])

    all_pass = bool(audits) and all(_audit_passed(f) for f in audits)
    hyp_results["H7"] = {
        "outcome": "supported" if all_pass else "failed",
        "evidence": f"{len(audits)} audit files passed={all_pass}"
        + (" (synthetic verification)" if args.synthetic else ""),
    }

    df_hyp = hypothesis_table(hyp_results)
    print(df_hyp.to_string(index=False))


if __name__ == "__main__":
    main()
