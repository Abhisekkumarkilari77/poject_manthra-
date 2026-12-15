# QACS-IDS: A Three-Signal Risk-Aware Lightweight Intrusion Detection Framework with Selective Prediction and Risk-Triggered Explainability Across Heterogeneous Network Benchmarks

## Abstract
Cross-domain network intrusion detection systems (NIDS) suffer severe performance degradation when deployed on unseen network distributions, adversarial perturbations, and resource-constrained environments. We present **QACS-IDS**, a lightweight, leakage-free intrusion detection framework combining a 200-tree class-balanced Random Forest with source-only isotonic probability calibration, three-signal risk fusion—predictive uncertainty ($U$), $k$-nearest-neighbor domain deviation ($D$), and physical flow constraint violations ($V$)—recall-protecting selective prediction (`Accept` / `Inspect`), and risk-triggered `RFShap` explainability. Across a retrospective three-benchmark evaluation (`CIC-IDS2017`, `UNSW-NB15`, and `23` CRC-verified `ToN-IoT` network CSVs; `6` cross-benchmark directions × `3` seeds = `18` single-source runs plus `9` leave-one-dataset-out (LODO) runs), cross-domain Macro-F1 drops by `-29.75` percentage points (`p_holm = 0.03125`), confirming severe distribution shift (Gap 1). At `80%` automatic coverage, our recall-protecting selective policy (`protect0.5`, $\lambda = 0.50$) preserves **`12.21%`** automatic attack recall (`100%` of ungated recall) while reducing accepted error from `58.32%` to `56.46%` (Gaps 2–3). Under `43,200` query-limited black-box evasion evaluations (`216` configurations), risk-based inspection blocks **`74.5%`** (`E1` transfer) and **`86.5%`** (`E3` transfer) of RF-evading attacks at budget `250`, while `E2/E4/E5/E6` reveal domain-threshold limitations (`0.0%` blocking; Gap 4). Across `54,000` paired SHAP evaluations (`72` cells), adversarial and cross-benchmark shifts degrade SHAP cosine stability by `-0.4275` and `-0.3248` (`p_raw = 0.015625`; Gap 5). Finally, risk-triggered SHAP saves **`82.18%`** mean explanation compute across all `18` runs with `0.0` flagged deletion-fidelity loss (`p_holm = 1.14e-05`; Gap 6), while adding only `0.0092 ms/flow` inference overhead (`33,774` flows/s, `49.44 MB` footprint).

## I. Introduction
Network Intrusion Detection Systems (NIDS) trained on one benchmark frequently fail when transferred to heterogeneous networks due to schema mismatches, class imbalance, and distribution shift. Moreover, deploying always-on post-hoc explainable AI (XAI) such as TreeSHAP on high-throughput traffic is computationally prohibitive, and adversarial flow perturbations can silently evade classifiers without triggering human review. QACS-IDS addresses these challenges in a single unified, leakage-isolated pipeline.

## II. Related Work
Prior cross-domain NIDS studies evaluate limited dataset pairs, omit semantic feature alignment audits, use fixed-confidence thresholding, or apply always-on SHAP without measuring explanation stability under adversarial or domain shifts.

## III. Identified Research Gaps (Gaps 1–8)
1. **Gap 1:** Cross-benchmark generalization across `CIC-IDS2017`, `UNSW-NB15`, and `ToN-IoT`.
2. **Gap 2:** Multi-signal risk fusion ($U, D, V$) vs. individual signals.
3. **Gap 3:** Selective prediction (`Accept` / `Inspect`) without sacrificing automatic attack recall.
4. **Gap 4:** Query-limited black-box evasion robustness (`transfer`, `score`, `label`).
5. **Gap 5:** SHAP attribution reliability under noise, domain shift, and adversarial evasion.
6. **Gap 6:** Risk-triggered explanation cost vs. fidelity preservation.
7. **Gap 7:** Strict source-only training/calibration and leakage prevention.
8. **Gap 8:** Semantic feature compatibility across heterogeneous flow schemas.

## IV. Proposed Methodology & System Architecture
QACS-IDS maps heterogeneous schemas onto `6` verified common primitives/derived features (`flow_duration_s`, `fwd_packets`, `bwd_packets`, `total_packets`, `packet_rate`, `fwd_bwd_pkt_ratio`), fits preprocessing (`SimpleImputer`, `RobustScaler`), a 200-tree `RandomForestClassifier`, and a 5-NN domain index on source training data only, fits `IsotonicRegression` on source calibration data, and calibrates risk weights and thresholds on source validation data using keyword-guarded `calibrate_weights_and_tau(hard=..., correct=...)`.

## V. Mathematical Formulation
For flow $x$, calibrated attack probability $p(x)$ yields binary entropy uncertainty $U(x) = H_2(p(x))$. Domain deviation is $D(x) = \min(1, \bar{d}_5(x) / s_{0.99})$, and constraint violation rate is $V(x) \in [0, 1]$ with `hard_invalid` flag. Fused risk is $R(x) = w_u U(x) + w_d D(x) + w_v V(x)$, and recall-protecting referral priority is $R(x) - \lambda \mathbb{I}(\hat{y}(x)=1)$ while always referring `hard_invalid` flows.

## VI. Experimental Setup
Experiments cover all `6` directed pairs (`E1`–`E6`) across `CIC-IDS2017`, `UNSW-NB15`, and `23` CRC-verified `ToN-IoT` network CSVs (`seeds 11, 22, 42`), plus `9` LODO runs (`UNSW+ToN→CIC`, `CIC+ToN→UNSW`, `CIC+UNSW→ToN`), with `164` protected files verified unchanged.

## VII. Classification & Cross-Domain Results (Gap 1 & LODO)
- **Single-source (`E1`–`E6`):** Mean Macro-F1 drops `-29.75 pp` (`0.6169 → 0.3194`, `p_holm = 0.03125`).
- **LODO (`9` runs):** `LODO_CIC` reaches `57.26%` attack recall (`47.86%` FPR, `0.4781` F1), outperforming single-source `E3` (`0.26%`) and `E5` (`39.65%`); `LODO_UNSW` (`0.17%` recall, `0.3113` F1) and `LODO_TON` (`2.68%` recall, `0.0605` F1) remain shift-limited.

## VIII. Robustness Analysis (Gap 4)
Across `216` configurations (`43,200` valid perturbations, `0` budget/arithmetic errors), at budget `250`, risk inspection blocks `74.5%` (`E1` transfer) and `86.5%` (`E3` transfer) of RF-evading flows; `E2, E4, E5, E6` show `0.0%` blocking because source-calibrated thresholds accept perturbed flows on those target domains.

## IX. Explainability Analysis (Gaps 5 & 6)
- **Gap 5 (`54,000` pairs):** `valid_adversarial` reduces SHAP cosine similarity from `0.9883` (`small_noise`) to `0.5608` (`-0.4275`, `p_raw = 0.015625`), and `cross_benchmark` reduces it to `0.6635` (`-0.3248`, `p_raw = 0.015625`).
- **Gap 6 (`90` strategy rows):** `risk_triggered_frozen` reduces mean SHAP time from `7.437s` (`always_on`) to `1.480s` (`82.18%` paired saving, `p_holm = 1.14e-05`) with `0.0` flagged fidelity loss and `100%` high-risk capture.

## X. Ablation Study (Gaps 2–3)
Across `810` rows (`9` methods), at `80%` coverage, `UV` (`0.5758` selective risk, `11.86%` accepted FPR) and `UD` (`0.5809`) outperform fixed `A7` (`0.5867`, `17.21%` FPR), while `protect0.5` preserves `12.21%` automatic attack recall at `56.46%` accepted error.

## XI. Statistical Validation & Lightweight Performance
All directional tests use paired Wilcoxon signed-rank tests with Holm-Bonferroni correction and 2,000-replicate grouped bootstrap CIs. Benchmark on `E1` seed `11` (`2,000` flows) confirms `49.44 MB` footprint, `0.0296 ms/flow` latency (`33,774.1` flows/s), `455.2 MB` peak RAM, and `38.72%` (`E1 s11`) to `82.18%` (18-run mean) SHAP savings.

## XII. Discussion
Rigorous evaluation reveals both genuine gains (`H1, H5, H6, H7, G8` supported; `protect0.5` preserves recall; `LODO_CIC` boosts recall) and honest negative/partial findings (`H2, H3` unsupported; `E2/E4/E5/E6` zero inspection blocking; `LODO_UNSW/TON` low recall).

## XIII. Limitations
1. Retrospective three-benchmark scope (`independent_sites = 0`; prospective confirmation remains `pending`).
2. `n = 6` transfer directions limits minimum exact one-sided Wilcoxon `p_raw` to `0.015625`.
3. `0` hard-invalid perturbations occurred in Gap 4 under source bounds (invalid rejection verified separately on unmodified `CIC` targets `E3 7/7`, `E5 8/8` and `18/18` software tests).
4. Directional byte counters and `CIC` `Protocol` remain excluded pending unit/alignment verification.

## XIV. Conclusion
QACS-IDS demonstrates an auditable, lightweight, leakage-free risk-aware IDS architecture with substantial XAI compute savings (`82.18%`) and quantified cross-benchmark boundaries across three heterogeneous datasets.

## XV. References
1. Sharafaldin et al., *CIC-IDS2017*, ICISSP 2018.
2. Moustafa & Slay, *UNSW-NB15*, MilCIS 2015.
3. Alsaedi et al., *ToN-IoT*, IEEE Access 2020.
4. Lundberg & Lee, *SHAP*, NeurIPS 2017.
5. Geifman & El-Yaniv, *SelectiveNet / Selective Prediction*, ICML 2019.
