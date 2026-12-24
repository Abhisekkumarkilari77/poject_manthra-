# Phase 13 — Research Paper Structured Outline (Extended QACS-IDS)

**Working Title:** *QACS-IDS: A Lightweight Multi-Signal Selective Intrusion Detection Framework with Adversarial Robustness and Risk-Triggered Explainability Across Heterogeneous Network Benchmarks*

1. **Abstract** — Summarize cross-benchmark scope (E1–E6), key numerical findings from `results/tables/main_summary.csv`, and honest status of H1–H6 from `results/tables/hypotheses_outcome.csv`.
2. **Introduction** — Motivate deployment failures under cross-benchmark shift, analyst fatigue from false alarms, black-box evasion, and expensive/fragile XAI; cite `docs/gap_matrix.csv`.
3. **Related Work** — Structured comparison grounded in `docs/literature_matrix.csv` (cross-dataset NIDS, selective prediction, realistic black-box attacks, SHAP reliability & efficiency, data leakage).
4. **Research Gaps and Problem Formulation** — Formalize Gaps 1–6 (core) + Gaps 7–8 (supporting methodological contributions) and pre-registered hypotheses `docs/hypotheses.yaml`.
5. **QACS-IDS Architecture** — Detail `FrozenPipeline`, calibrated Random Forest, `U(x)`, `D(x)`, `V(x)`, risk fusion `R(x)`, Accept/Inspect gate, and conditional SHAP + drift monitoring (`src/qacs.py`).
6. **Datasets and Semantic Feature Harmonisation** — Document CIC-IDS2017, UNSW-NB15, and ToN-IoT provenance (`results/reports/dataset_manifest.json`), quality reports, `configs/feature_mapping.yaml`, exclusions, and `results/tables/feature_compatibility.csv`.
7. **Experimental Methodology** — State source-only fitting/calibration rules (`results/reports/*_leakage_audit.json`), hyperparameter tuning, and multi-seed configuration (`configs/experiment_config.yaml`).
8. **Cross-Benchmark Evaluation (H1)** — Report within-dataset vs E1–E6 metrics (`results/tables/main_results.csv`, `results/graphs/cross_benchmark_heatmap.png`).
9. **Risk Fusion Ablation and Selective Prediction (H2, H3)** — Report A1–A7 (`results/tables/ablation_results.csv`) and risk-coverage tradeoffs (`results/tables/selective_results.csv`, `results/graphs/risk_coverage_*.png`).
10. **Query-Limited Black-Box Robustness (H4)** — Define threat model (`CONTROLLABLE` features, `QueryCounter`, `ConstraintValidator`) and report valid vs invalid evasion rates (`results/tables/attack_results.csv`, `results/graphs/attack_vs_budget.png`).
11. **SHAP Reliability and Risk-Triggered Explanations (H5, H6)** — Report 4 dimensions × 4 conditions (`results/tables/shap_reliability.csv`) and compute/latency savings (`results/tables/xai_latency.csv`).
12. **Efficiency and Cost Analysis** — Report per-flow latency, model size, and peak memory (`results/tables/baselines_*.csv`).
13. **Discussion and Limitations** — Explicitly state reduced common feature space, binary label collapse, feature-space threat model, `D(x)` calibration sensitivity, unsupported hypotheses, and literature search cutoff date.
14. **Conclusion and Future Work** — Summarize validated findings and next steps (packet-level crafting, multi-class taxonomies).
15. **References** — Full BibTeX entries corresponding to `docs/literature_matrix.csv`.
