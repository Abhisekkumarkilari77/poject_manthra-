"""Aggregate results, compute statistical tests & CIs, plots, and hypothesis outcomes (Phase 9)."""

import argparse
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
    hypothesis_table,
)
from src.utils.io import ensure_dir, load_yaml
from src.evaluation.hypothesis_checks import evaluate_classification, evaluate_h4, evaluate_h5, missing
from scripts.check_cohorts import verify_release
from src.evaluation.evidence_validator import FROZEN_SEEDS, SUPPORTED_EXPERIMENTS


def evaluate_h6(latency: pd.DataFrame, policy: dict) -> dict:
    """Require paired savings and full, equivalent explanations on the same referrals."""
    def inconclusive(reason):
        return {"outcome": "not supported / inconclusive", "evidence": reason}

    minimum = float(policy["min_savings_fraction"])
    tolerance = float(policy["fidelity_absolute_tolerance"])
    if not 0 < minimum < 1 or not 0 <= tolerance < 1:
        raise ValueError("Invalid H6 savings or fidelity policy")
    metrics = ["shap_time_s", "total_latency_ms_per_flow", "flagged_fidelity_gap",
               "n_flagged", "n_flagged_explained", "n_flows"]
    required = {"experiment", "seed", "strategy", "run_id", "data_mode",
                "flagged_ids_sha256", *metrics}
    if not required <= set(latency):
        return inconclusive("Missing paired flagged-flow measurements or run identity")
    pairs = latency[latency.strategy.isin(["always_on", "risk_triggered"])].copy()
    keys = ["experiment", "seed"]
    expected = {(e, s) for e in SUPPORTED_EXPERIMENTS for s in FROZEN_SEEDS}
    if (pairs.duplicated(keys + ["strategy"]).any()
            or set(zip(pairs.experiment, pairs.seed)) != expected
            or len(pairs) != 2 * len(expected)
            or pairs[list(required)].isna().any().any()
            or not pairs.data_mode.eq("real").all()):
        return inconclusive("Incomplete, duplicated or non-real H6 runs")
    pairs[metrics] = pairs[metrics].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(pairs[metrics].to_numpy(dtype=float)).all():
        return inconclusive("Missing or nonfinite H6 metrics")
    paired = pairs.set_index(keys + ["strategy"]).sort_index()
    base = paired.xs("always_on", level="strategy")
    risk = paired.xs("risk_triggered", level="strategy")
    if (not base.run_id.equals(risk.run_id)
            or not base.flagged_ids_sha256.equals(risk.flagged_ids_sha256)
            or not base.flagged_ids_sha256.astype(str).str.fullmatch("[a-f0-9]{64}").all()
            or not base.n_flows.equals(risk.n_flows)
            or not base.n_flagged.equals(risk.n_flagged)
            or not ((pairs.n_flagged > 0) & (pairs.n_flagged <= pairs.n_flows)
                    & (pairs.n_flagged == pairs.n_flagged_explained)).all()):
        return inconclusive("Unmatched cohorts or incomplete inspection capture")
    times = metrics[:2]
    if (base[times] <= 0).any().any() or (risk[times] < 0).any().any():
        return inconclusive("Invalid baseline or strategy timing")
    savings = (base[times] - risk[times]) / base[times]
    worst = (base.flagged_fidelity_gap - risk.flagged_fidelity_gap).abs().max()
    passed = (savings >= minimum).all().all() and worst <= tolerance
    return {
        "outcome": "supported" if passed else "not supported / inconclusive",
        "evidence": (f"{len(base)} matched runs, full flagged capture, "
                     f"minimum SHAP saving {savings.shap_time_s.min():.2%}, "
                     f"minimum latency saving {savings.total_latency_ms_per_flow.min():.2%}, "
                     f"required {minimum:.2%}, max flagged fidelity difference {worst:.6g} "
                     f"(tolerance {tolerance:g})"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate summary tables, statistical tests, and plots.")
    ap.add_argument("--synthetic", action="store_true", help="Tag run summary as synthetic validation")
    args = ap.parse_args()

    ensure_dir("results/tables")
    ensure_dir("results/graphs")

    hyp_results = {}
    policy = load_yaml("docs/hypotheses.yaml")
    contrasts = []

    def table(name):
        path = Path("results/tables") / f"{name}.csv"
        return pd.read_csv(path) if path.is_file() else None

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
            main_df["experiment"].astype(str).isin(["E1", "E2", "E3", "E4", "E5", "E6"])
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

        outcomes, records = evaluate_classification(
            main_df, table("ablation_results"), table("selective_results"), policy)
        hyp_results.update(outcomes)
        contrasts.extend(records)

    attack = table("attack_results")
    if attack is not None:
        plot_attack_vs_budget(attack, "results/graphs/attack_vs_budget.png")
    hyp_results["H4"], records = evaluate_h4(attack, table("attack_flow_results"), policy)
    contrasts.extend(records)

    reliability = table("shap_reliability")
    if reliability is not None:
        measured = reliability[reliability.condition_status != "not_run"] if (
            "condition_status" in reliability) else reliability
        if len(measured):
            plot_shap_reliability(measured, "results/graphs/shap_reliability.png")
    hyp_results["H5"], records = evaluate_h5(reliability, table("shap_pair_manifest"), policy)
    contrasts.extend(records)
    pd.DataFrame(contrasts).to_csv("results/tables/hypothesis_contrasts.csv", index=False)

    lat_path = Path("results/tables/xai_latency.csv")
    if lat_path.exists():
        lat_df = pd.read_csv(lat_path)
        plot_xai_latency(lat_df, "results/graphs/xai_latency.png")
        hyp_results["H6"] = evaluate_h6(lat_df, policy["H6"])

    if args.synthetic:
        hyp_results["H7"] = missing("Synthetic run")
    else:
        try:
            checked = verify_release()
        except (AssertionError, ValueError, FileNotFoundError, KeyError) as exc:
            hyp_results["H7"] = missing(f"Release verification failed: {exc}")
        else:
            checked.to_csv("results/tables/cohort_verification.csv", index=False)
            hyp_results["H7"] = {
                "outcome": "supported",
                "evidence": f"{len(checked)} real four-way splits verified, zero leakage violations, "
                            "six-feature mappings checked and frozen predictions reproduced",
            }

    df_hyp = hypothesis_table(hyp_results)
    print(df_hyp.to_string(index=False))


if __name__ == "__main__":
    main()
