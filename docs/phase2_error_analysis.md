# Phase 2 Step 2 — Error Analysis

## Scope

This analysis uses only the saved seed-11 Phase 2 predictions for CIC-IDS2017 and UNSW-NB15. It does not retrain models, change the baseline thresholds, or use target labels for fitting or threshold selection. Target labels are used only for post-hoc error analysis. The source partitions and target reservoir samples were reconstructed from the configured archive members and verified against saved labels, categories, member counts, thresholds, and confusion matrices.

Artifact audit: 2 selected reference runs passed; 1 complete historical run(s) were excluded from reference analysis, and 0 incomplete historical run(s) remain flagged in the audit.

The attached confusion matrix is the preserved initial E1 run (threshold 0.43, run ID `20261126T050313943120Z`). It is not the corrected reference E1 run. The analysis selects corrected E1 `20261126T051221890637Z` (threshold 0.49) and E2 `20261126T050313943120Z` (repository E3, threshold 0.89).

## Baseline artifact verification

| Experiment | Run ID | Direction | Threshold | Target rows | Prediction alignment |
|---|---|---|---:|---:|---|
| E1 | `20261126T051221890637Z` | cic → unsw | 0.49 | 82,332 | Saved labels/categories and confusion matrix matched reconstructed sample |
| E2 | `20261126T050313943120Z` | unsw → cic | 0.89 | 200,000 | Saved labels/categories and confusion matrix matched reconstructed sample |

The saved prediction CSVs contain no sample-ID column. The analysis reread configured archive members without extraction and reconstructed target rows using the same seeded reservoir sampler. It attached each row's archive member and zero-based row offset within that member (and native `id`/`Flow ID` where available). Labels, category strings, row counts, member counts, source split sizes, threshold decisions, confusion matrices, and saved aggregate metric tables were checked. Every selected reference run passed these checks.

The initial default-parameter E1 row has saved artifacts and is included in the audit, but it is not the selected reference run. Its confusion matrix belongs to that initial attempt and is not used for corrected E1 analysis.

## Measured error summary

| Experiment | Accuracy | Macro-F1 | Attack recall | FPR | FNR | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E1 | 50.0632% | 42.1658% | 11.9055% | 3.1865% | 88.0945% | 35,821 | 1,179 | 39,935 | 5,397 |
| E2 | 66.0405% | 44.7867% | 10.1388% | 20.2352% | 89.8612% | 128,084 | 32,493 | 35,426 | 3,997 |

## False negatives and attack-category recall

| Experiment | Target attack rows | Detected | Missed (FN) | Attack recall | FNR |
|---|---:|---:|---:|---:|---:|
| E1 | 45,332 | 5,397 | 39,935 | 11.905% | 88.095% |
| E2 | 39,423 | 3,997 | 35,426 | 10.139% | 89.861% |

Lowest-recall target attack categories (each dataset's taxonomy is kept separate):

| Experiment | Category | Support | Detected | Missed | Recall |
|---|---|---:|---:|---:|---:|
| E1 | Worms | 44 | 2 | 42 | 4.545% |
| E1 | Exploits | 11,132 | 570 | 10,562 | 5.120% |
| E1 | Reconnaissance | 3,496 | 255 | 3,241 | 7.294% |
| E1 | Fuzzers | 6,062 | 484 | 5,578 | 7.984% |
| E1 | Shellcode | 378 | 32 | 346 | 8.466% |
| E2 | Web Attack � Sql Injection | 4 | 0 | 4 | 0.000% |
| E2 | Bot | 135 | 0 | 135 | 0.000% |
| E2 | PortScan | 11,306 | 0 | 11,306 | 0.000% |
| E2 | SSH-Patator | 421 | 1 | 420 | 0.238% |
| E2 | DoS GoldenEye | 741 | 2 | 739 | 0.270% |

Attack-category precision and F1 are reported in the CSV as a binary-attack retrieval proxy: detected samples in that actual category divided by all binary Attack predictions. The model predicts only Benign/Attack, so these are not category-classifier precision/F1 scores.

## False positives and confidence

| Experiment | Benign rows | False positives | FPR | Benign precision | Benign recall | FDR | FP / 1,000 benign |
|---|---:|---:|---:|---:|---:|---:|---:|
| E1 | 37,000 | 1,179 | 3.186% | 47.285% | 96.814% | 17.929% | 31.86 |
| E2 | 160,577 | 32,493 | 20.235% | 78.334% | 79.765% | 89.046% | 202.35 |

False-positive archive-member counts and rates are in `false_positive_by_member.csv`. Confidence bands use the wrong-class probability: for FNs, P(Benign)=1−P(Attack); for FPs, P(Attack). Bands are low <0.60, medium [0.60, 0.90), and high ≥0.90. These fixed bins describe confidence; they do not recalibrate the model.

## Confusion-matrix interpretation

Each confusion-matrix PNG shows row-normalized percentages and raw counts. `confusion_matrix_analysis.csv` includes percentages of all target rows, the actual class, and the predicted class. Correctness is evaluated from the preserved saved binary predictions.

## Feature-level error investigation

`feature_error_comparison.csv` reports mean, median, standard deviation, min/max, quartiles, missing/non-finite share, zero share, and unique values for target TN/FP/FN/TP groups. `feature_distribution_statistics.csv` provides the same statistics for the exact source-train and target cohorts. These are associations, not causal effects.

The saved Random Forests support `feature_importances_` and TreeSHAP. `feature_importance.csv` contains global Gini importance and local SHAP summaries; `false_negative_feature_profiles.csv` and `false_positive_feature_profiles.csv` contain deterministic local examples. SHAP explains the saved RF's uncalibrated class-1 probability, not the calibrated probability or the QACS risk score.

| Experiment | Feature | FN median | TP median | Median gap / target IQR |
|---|---|---:|---:|---:|
| E1 | packet_rate | 181818 | 333333 | -0.6061 |
| E1 | flow_duration_s | 1.1e-05 | 6e-06 | 6.951e-06 |
| E1 | bwd_packets | 0 | 0 | 0 |
| E2 | packet_rate | 6.92024 | 666667 | -28.5 |
| E2 | fwd_bwd_pkt_ratio | 0.636364 | 2 | -1.636 |
| E2 | bwd_packets | 3 | 0 | 1 |

Median contrasts are descriptive. A feature's association with an error group does not establish that it caused the prediction.

| Experiment | Top saved-RF Gini features | Top local-SHAP FN features | Top local-SHAP FP features |
|---|---|---|---|
| E1 | flow_duration_s (0.237), packet_rate (0.180), fwd_bwd_pkt_ratio (0.162) | flow_duration_s (0.09379), total_packets (0.06698), packet_rate (0.06332) | flow_duration_s (0.2007), packet_rate (0.1664), bwd_packets (0.1123) |
| E2 | fwd_bwd_pkt_ratio (0.288), flow_duration_s (0.209), packet_rate (0.195) | flow_duration_s (0.1279), packet_rate (0.1207), bwd_packets (0.07658) | packet_rate (0.09984), total_packets (0.05455), fwd_bwd_pkt_ratio (0.04695) |

## False-positive concentration by archive member

| Experiment | Target member | Benign rows | False positives | FPR |
|---|---|---:|---:|---:|
| E1 | UNSW-NB15 dataset/CSV Files/Training and Testing Sets/UNSW_NB15_testing-set.csv | 37,000 | 1,179 | 3.186% |
| E2 | MachineLearningCVE/Monday-WorkingHours.pcap_ISCX.csv | 37,245 | 7,997 | 21.471% |
| E2 | MachineLearningCVE/Wednesday-workingHours.pcap_ISCX.csv | 31,077 | 6,228 | 20.041% |
| E2 | MachineLearningCVE/Tuesday-WorkingHours.pcap_ISCX.csv | 30,657 | 6,192 | 20.198% |
| E2 | MachineLearningCVE/Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv | 20,275 | 4,250 | 20.962% |
| E2 | MachineLearningCVE/Friday-WorkingHours-Morning.pcap_ISCX.csv | 13,431 | 2,682 | 19.969% |
| E2 | MachineLearningCVE/Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv | 11,892 | 2,342 | 19.694% |
| E2 | MachineLearningCVE/Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv | 9,078 | 1,819 | 20.037% |
| E2 | MachineLearningCVE/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv | 6,922 | 983 | 14.201% |

## Cross-dataset feature distribution and imbalance

| Experiment | Feature | Full-sample KS D | Permutation p (sampled) | BH-adjusted p | Wasserstein | Source-bin PSI |
|---|---|---:|---:|---:|---:|---:|
| E1 | flow_duration_s | 0.3279 | 0.002 | 0.002 | 13.884 | 4.3457 |
| E1 | bwd_packets | 0.2791 | 0.002 | 0.002 | 15.389 | 3.0273 |
| E1 | packet_rate | 0.3248 | 0.002 | 0.002 | 98798 | 2.1181 |
| E2 | packet_rate | 0.3804 | 0.002 | 0.002 | 1.1408e+05 | 2.3354 |
| E2 | total_packets | 0.3237 | 0.002 | 0.002 | 34.683 | 1.6338 |
| E2 | flow_duration_s | 0.3838 | 0.002 | 0.002 | 13.527 | 1.2708 |

The KS p-values use a deterministic equal-size sample and permutation test, which handles ties; full-partition KS D, Wasserstein distance, and source-quantile PSI are also reported. BH correction covers all feature-direction tests in this run. Source quantile bins are fixed per source feature, with smoothing for empty bins. PSI magnitude cutoffs are descriptive heuristics, not significance tests.

| Experiment | Cohort | Dataset | Benign % | Attack % | Majority/minority ratio |
|---|---|---|---:|---:|---:|
| E1 | source_train | cic | 80.303% | 19.697% | 4.077 |
| E1 | source_validation | cic | 80.230% | 19.770% | 4.058 |
| E1 | target_test | unsw | 44.940% | 55.060% | 1.225 |
| E2 | source_train | unsw | 31.909% | 68.091% | 2.134 |
| E2 | source_validation | unsw | 32.059% | 67.941% | 2.119 |
| E2 | target_test | cic | 80.288% | 19.712% | 4.073 |

`attack_representation.csv` lists source-train, source-validation, and target categories with counts. Category names are not treated as a verified mapping between CIC-IDS2017 and UNSW-NB15.

## Evidence-based root-cause findings

- Prevalence differences and measured feature drift are confirmed observations. Their individual causal contributions to the errors are not established by this analysis.
- Target categories absent by exact text from source category strings are not proof of missing semantic classes because the two taxonomies lack a verified crosswalk.
- A mapping defect and a Random Forest capacity limitation are not established. The saved mapping marks the three base features as equivalent/transformable; no model family or feature-removal comparison was run in this analysis.
- Threshold proximity is diagnostic only. The saved source-only threshold is unchanged; no target-label threshold optimization was performed.

| Experiment | Candidate | Status | Severity | Evidence |
|---|---|---|---|---|
| E1 | class_prevalence_shift | measured_association | high | Source-train attack prevalence 19.697% vs target 55.060% (difference +35.363 pp). This is measured; aggregate data do not establish it as the sole cause. |
| E1 | feature_distribution_shift | measured_association | high | Highest PSI is flow_duration_s=4.3457; Wasserstein=13.8838. PSI thresholds are descriptive heuristics; the shift is not proof of causal impact. |
| E1 | threshold_sensitivity | measured_diagnostic | high | At the saved source-selected threshold 0.49, 0.00% of FNs have p(Attack) within 0.05 below threshold; 33.50% of FPs lie within 0.05 above it. This is post-hoc diagnostic only; no target threshold was selected. |
| E1 | attack_category_representation | unresolved | high | 9 target attack-category strings are absent from the source-train category strings. Dataset taxonomies differ and no verified crosswalk exists, so this is not confirmation of missing semantic training classes. |
| E1 | feature_semantic_mismatch | not_established | moderate | Saved mapping marks the three base features as equivalent/transformable for this pair. Statistical shift is measured, but a semantic mapping defect has not been demonstrated. |
| E1 | data_quality | measured_screen | low | Maximum missing/non-finite fraction over harmonized source-train and target features is 0.0000%. Labels/categories and invalid values are separately enumerated in the artifact/feature reports. |
| E1 | model_capacity_or_algorithm | untested | unknown | This phase uses one saved Random Forest per direction and does not compare alternative model families or retrain. Model limitation as a root cause is unproven. |
| E2 | class_prevalence_shift | measured_association | high | Source-train attack prevalence 68.091% vs target 19.712% (difference -48.380 pp). This is measured; aggregate data do not establish it as the sole cause. |
| E2 | feature_distribution_shift | measured_association | high | Highest PSI is packet_rate=2.3354; Wasserstein=114081. PSI thresholds are descriptive heuristics; the shift is not proof of causal impact. |
| E2 | threshold_sensitivity | measured_diagnostic | high | At the saved source-selected threshold 0.89, 2.52% of FNs have p(Attack) within 0.05 below threshold; 1.67% of FPs lie within 0.05 above it. This is post-hoc diagnostic only; no target threshold was selected. |
| E2 | attack_category_representation | unresolved | high | 13 target attack-category strings are absent from the source-train category strings. Dataset taxonomies differ and no verified crosswalk exists, so this is not confirmation of missing semantic training classes. |
| E2 | feature_semantic_mismatch | not_established | moderate | Saved mapping marks the three base features as equivalent/transformable for this pair. Statistical shift is measured, but a semantic mapping defect has not been demonstrated. |
| E2 | data_quality | measured_screen | low | Maximum missing/non-finite fraction over harmonized source-train and target features is 0.0000%. Labels/categories and invalid values are separately enumerated in the artifact/feature reports. |
| E2 | model_capacity_or_algorithm | untested | unknown | This phase uses one saved Random Forest per direction and does not compare alternative model families or retrain. Model limitation as a root cause is unproven. |

## Recommended next experiments (not implemented here)

1. Validate a dataset-specific category crosswalk and report unseen/rare categories without merging unverified labels.
2. Compare source-only calibration/threshold objectives under predeclared operating constraints; retain target labels for final one-time evaluation.
3. Test feature compatibility and controlled feature ablations against the measured drift, preserving the current target split as holdout.
4. Evaluate class-representation strategies only in source train/validation and compare against this saved baseline; do not infer a gain from target-only tuning.

## Limitations, commands, and outputs

- One seed and one model per direction; no confidence intervals or claims of cross-seed reliability.
- Saved probabilities and predictions are used unchanged. The fitted models are loaded only for feature importance and SHAP; no model is fit and no new predictions are substituted for saved outputs.
- No archive was extracted or modified. Archive paths and baseline-recorded hashes are saved in `metadata/analysis_config.json`; current archive byte sizes and reconstructed sample alignments were checked. Full archive hashes were not recomputed to avoid another sequential read of the very large UNSW archive.

Command:

```text
python -B scripts/run_phase2_error_analysis.py --experiments E1 E2
```

The required CSVs, plots, configuration, and run log are under `results/phase2/error_analysis/`. The report is saved at `docs/phase2_error_analysis.md`.
