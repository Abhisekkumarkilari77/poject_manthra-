"""Phase 12 & 14 output manifest checker."""

import pathlib

# Artifacts required for gaps 2-7 evidence.
# E2/E4/E5/E6 are blocked until ToN-IoT archive is verified; only E1/E3 required.
REQUIRED = [
    "results/reports/dataset_manifest.json",
    "results/tables/baselines_cic.csv",
    "results/tables/main_results.csv",
    # Gap 2
    "results/tables/ablation_results.csv",
    # Gap 3
    "results/tables/selective_results.csv",
    "results/graphs/risk_coverage_E1.png",
    "results/graphs/risk_coverage_E3.png",
    # Gap 4
    "results/tables/attack_results.csv",
    "results/graphs/attack_vs_budget.png",
    # Gap 5
    "results/tables/shap_reliability.csv",
    "results/tables/shap_reliability_summary.csv",
    # Gap 6
    "results/tables/xai_latency.csv",
    "results/tables/xai_latency_summary.csv",
    "results/graphs/xai_latency.png",
    # Gap 7
    "results/tables/leakage_audit_summary.csv",
    # Gap 8
    "results/tables/feature_compatibility.csv",
]

# These are produced by make_tables.py after run_gap_evidence.py completes.
REQUIRED_AFTER_MAKE_TABLES = [
    "results/tables/hypotheses_outcome.csv",
    "results/graphs/cross_benchmark_heatmap.png",
    "results/graphs/shap_reliability.png",
]


def main() -> None:
    missing = [p for p in REQUIRED if not pathlib.Path(p).exists()]
    missing_post = [p for p in REQUIRED_AFTER_MAKE_TABLES if not pathlib.Path(p).exists()]
    if missing:
        print("MISSING (run scripts/run_gap_evidence.py):", missing)
    if missing_post:
        print("MISSING (run scripts/make_tables.py after evidence run):", missing_post)
    if not missing and not missing_post:
        print("All required artifacts present.")
    raise SystemExit(1 if (missing or missing_post) else 0)


if __name__ == "__main__":
    main()
