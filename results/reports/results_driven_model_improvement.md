# Results-driven model diagnosis and controlled improvement

**Scope:** available files in `Data_sets/` only. No external data used. This report distinguishes newly rerun results from earlier saved experiments and blocked experiments. All target thresholds and model choices were selected from source data only.

## Executive findings

- The reproducible real-data directions are CIC-IDS2017 → UNSW-NB15 (E1) and UNSW-NB15 → CIC-IDS2017 (E3). Both were rerun with seed 11 using the existing six-feature Random Forest pipeline.
- A controlled threshold-only change improved CIC → UNSW attack recall from **11.91% to 17.01%**, Macro-F1 from **42.17% to 46.19%**, and accuracy from **50.06% to 52.22%**. The threshold was chosen on CIC validation by maximizing attack recall subject to the configured 5% FPR cap. Target FPR was **4.64%**. This is a measurable operating-point improvement for this direction and seed, not evidence of reliable generalization across datasets.
- Transfer remains poor. E1 misses 82.99% of UNSW attacks at the selected threshold. E3 misses 89.86% of CIC attacks and has target FPR 20.24%. In-domain/source-validation performance is much higher than transfer performance.
- The ToN-IoT archive is truncated during the project’s streaming reader operation. The configured run fails during archive listing, before model fitting. Therefore four of the six directed transfers and ToN-IoT’s dataset-specific report are blocked; no values are imputed.
- These are single-seed results. They do not support confidence intervals or statistical significance claims.

## Dataset integrity and scope

| Dataset | Available archive status | What was evaluated |
|---|---|---|
| CIC-IDS2017 | `MachineLearningCSV.zip` is readable and has eight configured CSV members. Its schema lacks `Protocol`. | Up to 200,000 sampled rows; features restricted to duration and packet counts / derived packet features. |
| UNSW-NB15 | Streaming `tar` listing and configured training/testing CSV reads work. | Official training-set CSV used as E3 source; official testing-set CSV used as E1 target (82,332 rows). |
| ToN-IoT | The archive lists 23 configured network CSV members, then extraction reports truncated input. The project’s configured loader fails. | No valid model evaluation. |

The large archives remain compressed; no dataset was extracted to disk. `python scripts/run_all.py --stage cross_benchmark --seeds 1` failed while listing ToN-IoT. This is a data integrity blocker, not a model result.

## Existing baseline diagnosis

Saved prior E1 seed-11 reports (`experiments/E1_baseline_v2`) show accuracy 53.27%, Macro-F1 47.93%, attack recall 19.29%, and FPR 5.09%. Its confusion matrix is TN=35,117, FP=1,883, FN=36,587, TP=8,745. That run is retained as historical evidence, but it is not the controlled comparator for the new threshold experiment: the current rerun changed source sampling/split artifacts and now explicitly logs target predictions and categories.

The controlled comparator is the new E1 run at the original Macro-F1-under-FPR-cap threshold (same seed, source sample, and model as the alternative threshold run):

| E1 CIC → UNSW, seed 11 | Source threshold | Accuracy | Precision | Attack recall | Macro-F1 | FPR | FNR |
|---|---:|---:|---:|---:|---:|---:|---:|
| Source-validation Macro-F1 objective | 0.49 | 50.06% | 82.07% | 11.91% | 42.17% | 3.19% | 88.09% |
| Source-validation attack-recall objective | 0.36 | 52.22% | 81.80% | 17.01% | 46.19% | 4.64% | 82.99% |

The second threshold produces 2,316 fewer false negatives and 537 more false positives on UNSW. Its confusion matrix (benign/attack rows, benign/attack prediction columns) is [[35,284, 1,716], [37,619, 7,713]], versus [[35,821, 1,179], [39,935, 5,397]] for the default threshold. Target FPR remains below 5%, but the operating point uses almost all of that budget. ROC-AUC and PR-AUC are unchanged (70.22% and 73.76%): the threshold improves a decision trade-off, not ranking quality or model representation.

CIC source-validation performance for the two settings is close: Macro-F1 89.35% / attack recall 84.72% at threshold 0.49 versus Macro-F1 89.32% / attack recall 84.96% at threshold 0.36. Source validation FPR remains below 5% in both. The target-side gain is therefore consistent with a different valid source-selected operating point; it does not demonstrate a new feature or classifier improvement.

## Dataset-level performance reports

### CIC-IDS2017

- **Measured roles:** E1 source validation; E3 target test sample of 200,000 rows. These are not independent same-dataset train/test results.
- **E1 source validation:** accuracy 93.14%, Macro-F1 89.35%, attack recall 84.72%, FPR 4.79% at the default objective. At the alternate threshold, attack recall is 84.96%, FPR 4.89%.
- **E3 CIC target:** accuracy 66.04%, Macro-F1 44.79%, attack recall 10.14%, FPR 20.24%; ROC-AUC 44.96%. Confusion matrix is [[128,084, 32,493], [35,426, 3,997]]. Target CIC sample has 39,423 attacks among 200,000 rows (19.71%). Always predicting benign would yield 80.29% accuracy, so the model is worse than this majority-class accuracy baseline. Macro-F1 and class recall expose the failure that accuracy alone can hide.
- **Worst E3 target categories:** PortScan 0/11,306 detected; DDoS 300/8,898 (3.37%); DoS GoldenEye 2/741 (0.27%); SSH-Patator 1/421 (0.24%). DoS Hulk is better at 21.87% (3,581/16,372). Small categories such as Heartbleed (2 samples) are not reliable estimates.
- **Top E1 source RF importances:** flow duration 0.237, packet rate 0.180, forward/backward packet ratio 0.162, backward packets 0.160, total packets 0.132, forward packets 0.130. These are model impurity importances, not causal effects or SHAP explanations.
- **Supported diagnosis:** the source model fits CIC validation well but transfers poorly to UNSW and also fails in the reverse direction on CIC. The available feature compatibility table reports E1 CIC/UNSW PSI from 0.76 to 3.93 across the selected/derived features (mean PSI 1.94) and mean KS 0.381. This is evidence of substantial measured feature-distribution shift, but does not isolate which shift causes each error.

### UNSW-NB15

- **E3 source validation:** accuracy 83.62%, Macro-F1 82.74%, attack recall 78.21%, FPR 4.91% at threshold 0.89.
- **E1 target testing:** 82,332 official testing-set rows, 45,332 attacks (55.05%). At the controlled alternate threshold, accuracy is 52.22%, Macro-F1 46.19%, attack recall 17.01%, FPR 4.64%. Predicting every row as attack would yield 55.05% accuracy, above this model’s accuracy. The prior/default threshold run’s accuracy is 50.06%.
- **Worst E1 attack categories at the retained attack-recall threshold:** Exploits 761/11,132 (6.84%); Worms 3/44 (6.82%, very small support); Reconnaissance 378/3,496 (10.81%); Fuzzers 761/6,062 (12.55%); DoS 602/4,089 (14.72%). Generic is 4,764/18,871 (25.25%). These remain low despite the threshold improvement.
- **Top E3 source RF importances:** forward/backward packet ratio 0.288, flow duration 0.209, packet rate 0.195, backward packets 0.140, total packets 0.100, and forward packets 0.068. These impurity importances are model-specific, not causal explanations.
- **Supported diagnosis:** target labels have a different class prevalence from the CIC source validation split (55.05% attack on UNSW target versus 19.77% attack in CIC source validation). Feature shift is also measured in `domain_shift_report.csv`. This explains why source-calibrated thresholds do not preserve target operating characteristics. The cross-dataset scores alone do not determine whether class prior shift, class-conditional feature shift, label-taxonomy differences, or feature extraction differences dominate.

### ToN-IoT

- **Baseline/model/category performance:** unavailable. The configured archive read fails on truncated input before rows can be loaded reliably.
- **Root cause:** archive integrity/read failure, not an observed classifier limitation. The configured ToN packet-count features are also marked `needs_verification`; they must stay excluded until the archive/schema and measurement semantics can be checked.

## Six-direction cross-dataset evaluation

| Direction | Source validation (seed 11) | Target test (seed 11) | Macro-F1 drop | Attack-recall drop | Status |
|---|---|---|---:|---:|---|
| CIC → UNSW | 89.35% / 84.72% recall at default threshold; 89.32% / 84.96% recall at alternate threshold | 46.19% / 17.01% recall, alternate threshold | 43.13 pp (alternate) | 67.95 pp (alternate) | Measured; target threshold alternative selected on source only |
| UNSW → CIC | 82.74% / 78.21% recall | 44.79% / 10.14% recall | 37.95 pp | 68.08 pp | Measured |
| CIC → ToN-IoT | — | — | — | — | Blocked by truncated ToN-IoT archive |
| ToN-IoT → CIC | — | — | — | — | Blocked by truncated ToN-IoT archive |
| UNSW → ToN-IoT | — | — | — | — | Blocked by truncated ToN-IoT archive |
| ToN-IoT → UNSW | — | — | — | — | Blocked by truncated ToN-IoT archive |

E1 uses a different label prevalence between source validation and target test. E3 has a source-validation FPR of 4.91% but target FPR of 20.24%, with ROC-AUC below 0.5. This supports severe transfer failure and directional asymmetry in the measured setup. The evaluation cannot identify a causal root cause from aggregate metrics alone.

## Research gaps and defensible contribution

Cross-dataset NIDS generalization and common feature sets have prior work; they are important evaluation problems but not, by themselves, new contributions. Apruzzese et al. proposed cross-evaluation across multiple NIDS datasets, and Sarhan et al. evaluated common feature sets / NetFlow variants. A defensible contribution here would be a reproducible source-only evaluation with per-category performance, explicit thresholds and FPR trade-offs, and compatibility checks for the exact available archives—not a claim that cross-evaluation or feature harmonization is unstudied. ([Apruzzese et al.](https://arxiv.org/abs/2203.04686), [Sarhan et al.](https://arxiv.org/abs/2104.07183))

The possible contribution around joint uncertainty, domain unfamiliarity, validity checks, and selective review remains a hypothesis: saved real-data A1–A7 ablations are absent, so benefit over simpler uncertainty-only or confidence baselines has not been demonstrated. Reject-option / abstention methods exist, so “rarely formulated for NIDS” needs a systematic review and should not be stated categorically. ([Selective classification foundation](https://arxiv.org/abs/1705.08500))

Black-box attacks and explanation robustness are also active research areas. The code implements attack and SHAP analysis components, but current real-data outputs do not include attack-budget or explanation-reliability results. The project cannot yet claim novelty or effectiveness there. Leakage audits and semantic validation are best framed as methodological controls rather than new algorithms; security ML evaluation pitfalls are already documented. ([Arp et al., USENIX Security 2022](https://www.usenix.org/conference/usenixsecurity22/presentation/arp))

The currently supported empirical contribution is narrower: under CIC-only validation and a fixed FPR constraint, selecting a recall-focused threshold yielded a measurable target operating-point trade-off on CIC → UNSW for one seed. It needs multi-seed confirmation and comparisons against calibrated alternatives before being generalized.

## Controlled improvement and experiment history

1. **Existing feature ablation:** saved `feature_ablation.csv` shows E1-FE2 changed Macro-F1 from 47.93% to 47.96% and attack recall from 19.29% to 19.33% in the historical runs. This does not support retaining the extra derived features as a meaningful performance improvement.
2. **Existing class-weight ablation:** `class_weight_comparison_seed11.csv` shows source-validation Macro-F1 86.88% (`balanced`) versus 87.43% (`balanced_subsample`). Historical UNSW target reports show no meaningful gain. Do not claim a transfer improvement from the source-validation result alone.
3. **New threshold ablation:** same CIC seed-11 source sample, same RF model, same feature set and preprocessing; only threshold objective changes. Selecting attack recall under source-validation FPR ≤5% raised target attack recall by 5.11 percentage points and Macro-F1 by 4.02 points, with FPR rising 1.45 points. This is retained as an explicit operating-point option; whether to prefer it depends on the acceptable false-alarm budget.
4. **Runtime portability:** RF worker count is now bounded to one for restricted/laptop environments. The frozen historical estimator’s `n_jobs` is treated as runtime configuration, not part of the model’s statistical hyperparameters. KNN domain scoring also uses a single worker and KD-tree index to avoid denied worker creation.
5. **No evidence yet for architecture/ensemble, oversampling, feature-selection, or domain-adaptation gains.** These were not selected or claimed because the complete six-pair data and controlled multi-seed results are unavailable. Target labels were not used to select the alternate threshold or fit preprocessing.

## Reproducibility and limitations

- Newly rerun E1 and E3 leakage audits pass and identify source-only preprocessing, model fitting, calibration, risk fitting, and target-only final evaluation.
- Per-target predictions, per-attack-category detection counts, source-validation reports, confusion matrices, and E1 source feature importances are saved with the run outputs.
- Only seed 11 was rerun due laptop runtime. No confidence intervals, paired significance tests, or claims of consistency across seeds are justified.
- E1/E3 source validation is not a separately held-out in-domain test in the single-pair run configuration; do not label it as within-dataset test performance.
- Inference latency and memory were not measured for these cross-benchmark runs. Feature importances do not replace SHAP reliability analysis.
- The current shared feature space is deliberately small. Byte and protocol feature compatibility cannot be asserted from the available CIC archive. No domain adaptation was evaluated; target-label threshold diagnostics remain diagnostic only and were not used to select the reported thresholds.

## Saved evidence

- Controlled metric table: `results/reports/controlled_model_comparison.csv`
- Target predictions: `results/predictions/E1_s11.csv`, `results/predictions/E3_s11.csv`
- Per-category results: `results/reports/attack_categories_E1_s11.csv`, `results/reports/attack_categories_E3_s11.csv`
- Validation reports: `results/reports/source_validation_E1_cic_s11.json`, `results/reports/source_validation_E3_unsw_s11.json`
- Classification reports: `results/reports/classification_E1_s11.json`, `results/reports/classification_E3_s11.json`
- CIC-source feature importance: `results/reports/feature_importance_E1_cic_s11.csv`
- Leakage audits: `results/reports/E1_s11_leakage_audit.json`, `results/reports/E3_s11_leakage_audit.json`
