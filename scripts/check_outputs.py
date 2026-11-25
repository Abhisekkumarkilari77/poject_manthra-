"""Phase 12 & 14 output manifest checker."""

import pathlib

REQUIRED = [
    "results/reports/dataset_manifest.json",
    "results/tables/baselines_cic.csv",
    "results/tables/main_results.csv",
    "results/tables/ablation_results.csv",
    "results/tables/selective_results.csv",
    "results/tables/attack_results.csv",
    "results/tables/shap_reliability.csv",
    "results/tables/xai_latency.csv",
    "results/tables/hypotheses_outcome.csv",
    "results/tables/feature_compatibility.csv",
    "results/graphs/cross_benchmark_heatmap.png",
    "results/graphs/risk_coverage_E1.png",
    "results/graphs/attack_vs_budget.png",
    "results/graphs/shap_reliability.png",
    "results/graphs/xai_latency.png",
]


def main() -> None:
    missing = [p for p in REQUIRED if not pathlib.Path(p).exists()]
    print("MISSING:", missing or "none")
    raise SystemExit(1 if missing else 0)


if __name__ == "__main__":
    main()
