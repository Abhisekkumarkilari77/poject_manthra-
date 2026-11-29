# Phase 1 Novelty Note — Extended QACS-IDS

> **Scope note:** This note frames the planned novelty claims prior to empirical testing and literature expansion. Final novelty claims must be verified against up-to-date database searches (IEEE Xplore, ACM DL, Scopus, arXiv, Google Scholar, 2019–present).

## Core Contributions (Gaps 1–6)
1. **Cross-Benchmark Generalisation (Gap 1):** Prior work (e.g., Apruzzese et al., Sarhan et al.) documents severe cross-dataset performance drops across CIC-IDS2017, UNSW-NB15, and ToN-IoT, but typically stops at reporting degradation or using target-domain adaptation. Here, all six directed source→target pairs (E1–E6) are evaluated strictly zero-shot with frozen source pipelines.
2. **Three-Signal Risk Engine (Gap 2):** Individual uncertainty (`U`), OOD/unfamiliarity (`D`), or constraint (`V`) checks exist in isolation. Combining calibrated predictive entropy, source-reference distance/reconstruction unfamiliarity, and domain-specific protocol validity into a calibrated risk score `R(x)` — validated via component ablations A1–A7 at matched coverages — remains underexplored in NIDS.
3. **False-Alarm-Aware Selective Prediction (Gap 3):** Selective classification (accept vs. inspect/abstain) is common in vision/medical domains, yet rarely formulated for network intrusion detection where false alarms (FPR) on accepted traffic directly determine SOC analyst overload.
4. **Query-Limited Black-Box Robustness with Validity Auditing (Gap 4):** Adversarial NIDS papers often assume white-box access or ignore protocol/semantic validity. Evaluating transfer, score-based, and label-only attacks under strict query budgets `Q ∈ {25, 50, 100, 250}` while reporting valid vs. invalid perturbations separately addresses a persistent methodological gap.
5. **Multi-Dimensional SHAP Reliability Monitoring (Gap 5):** XAI-based IDS studies frequently present SHAP plots qualitatively without measuring fidelity, stability, consistency, and adversarial robustness separately across clean, noisy, adversarial, and cross-domain inputs.
6. **Risk-Triggered Lightweight Explanation (Gap 6):** Running SHAP on every high-throughput flow is computationally prohibitive. Triggering SHAP conditionally (`R(x) > τ_e` or Inspect events) reduces latency and compute while targeting explanations where predictions are least reliable.

## Supporting Methodological Contributions (Gaps 7–8)
- **Gap 7 (Leakage-Free Cross-Domain Calibration):**  Enforces programmatic separation (`DataSplit`, `FrozenPipeline`, `require_source`) so that preprocessing, probability calibration, risk weights, thresholds (`τ`, `τ_e`), and normalisation constants never touch target-domain data.
- **Gap 8 (Feature Semantic Compatibility):** Formalises semantic, unit, and directionality verification (`equivalent` / `transformable` / `incompatible`) before constructing the shared feature space, avoiding silent unit mismatches (e.g., microseconds vs. seconds).

*Gaps 7 and 8 are framed strictly as supporting methodological contributions rather than novel standalone algorithms.*
