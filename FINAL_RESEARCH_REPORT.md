# Final research report

25 December 2026. CIC-IDS2017 and UNSW-NB15.

## Main result

- **G9 is verified within each dataset.** Adversarial training keeps 88.4% (CIC) and 80.6% (UNSW) of attacks after the strongest attack. The old joint loss keeps 78.0% and 25.7%. Clean macro-F1 also rises.
- **G5 is unsupported.** Explanation strength does not reveal wrong decisions. Entropy does so within a dataset.
- **G11 is unsupported.** The selected loss gains +0.151 from CIC to UNSW but loses 0.129 from UNSW to CIC.
- **Over all 11 gaps:** 4 verified, 3 partially verified, 4 unsupported, 0 blocked, 0 not implemented.

## Criteria fixed in advance

| Gap | Criterion | Expected | Measured | Measured minus limit | Seeds meeting it | Met |
| --- | --- | --- | --- | --- | --- | --- |
| G5 | E01 lightgbm: wrong decisions flagged | >= 0.80 | 0.391 | -0.409 | 0 of 6 | **no** |
| G5 | E01 lightgbm: correct decisions flagged | <= 0.20 | 0.183 | -0.017 | 6 of 6 | yes |
| G5 | E01 lightgbm: error-detection AUROC | >= 0.80 | 0.749 | -0.051 | 1 of 6 | **no** |
| G5 | E01 net_full: wrong decisions flagged | >= 0.80 | 0.290 | -0.510 | 0 of 6 | **no** |
| G5 | E01 net_full: correct decisions flagged | <= 0.20 | 0.181 | -0.019 | 6 of 6 | yes |
| G5 | E01 net_full: error-detection AUROC | >= 0.80 | 0.518 | -0.282 | 0 of 6 | **no** |
| G5 | E02 lightgbm: wrong decisions flagged | >= 0.80 | 0.996 | +0.196 | 6 of 6 | yes |
| G5 | E02 lightgbm: correct decisions flagged | <= 0.20 | 0.178 | -0.022 | 6 of 6 | yes |
| G5 | E02 lightgbm: error-detection AUROC | >= 0.80 | 0.962 | +0.162 | 6 of 6 | yes |
| G5 | E02 net_full: wrong decisions flagged | >= 0.80 | 0.308 | -0.492 | 0 of 6 | **no** |
| G5 | E02 net_full: correct decisions flagged | <= 0.20 | 0.171 | -0.029 | 6 of 6 | yes |
| G5 | E02 net_full: error-detection AUROC | >= 0.80 | 0.723 | -0.077 | 2 of 6 | **no** |
| G5 | E03 lightgbm: wrong decisions flagged | >= 0.80 | 0.056 | -0.744 | 0 of 6 | **no** |
| G5 | E03 lightgbm: correct decisions flagged | <= 0.20 | 0.040 | -0.161 | 6 of 6 | yes |
| G5 | E03 lightgbm: error-detection AUROC | >= 0.80 | 0.386 | -0.414 | 0 of 6 | **no** |
| G5 | E03 net_full: wrong decisions flagged | >= 0.80 | 0.600 | -0.200 | 4 of 6 | **no** |
| G5 | E03 net_full: correct decisions flagged | <= 0.20 | 0.244 | +0.044 | 3 of 6 | **no** |
| G5 | E03 net_full: error-detection AUROC | >= 0.80 | 0.727 | -0.073 | 1 of 6 | **no** |
| G5 | E04 lightgbm: wrong decisions flagged | >= 0.80 | 0.970 | +0.170 | 6 of 6 | yes |
| G5 | E04 lightgbm: correct decisions flagged | <= 0.20 | 0.736 | +0.536 | 0 of 6 | **no** |
| G5 | E04 lightgbm: error-detection AUROC | >= 0.80 | 0.838 | +0.038 | 4 of 6 | yes |
| G5 | E04 net_full: wrong decisions flagged | >= 0.80 | 0.231 | -0.569 | 0 of 6 | **no** |
| G5 | E04 net_full: correct decisions flagged | <= 0.20 | 0.337 | +0.137 | 0 of 6 | **no** |
| G5 | E04 net_full: error-detection AUROC | >= 0.80 | 0.335 | -0.465 | 0 of 6 | **no** |
| G9 | E01 adversarial network: recall after the strongest attack | >= 0.70 | 0.884 | +0.184 | 6 of 6 | yes |
| G9 | E01 adversarial network: macro-F1 drop from net_full | <= 0.01 | -0.012 | -0.022 | 6 of 6 | yes |
| G9 | E02 adversarial network: recall after the strongest attack | >= 0.70 | 0.806 | +0.106 | 6 of 6 | yes |
| G9 | E02 adversarial network: macro-F1 drop from net_full | <= 0.01 | -0.034 | -0.044 | 6 of 6 | yes |
| G11 | E01 class-heavy network: macro-F1 loss from net_base | <= 0.01 | -0.011 | -0.021 | 6 of 6 | yes |
| G11 | E02 class-heavy network: macro-F1 loss from net_base | <= 0.01 | -0.024 | -0.034 | 6 of 6 | yes |
| G11 | E03 class-heavy network: macro-F1 gain over net_base | >= 0.01 | 0.151 | +0.141 | 6 of 6 | yes |
| G11 | E04 class-heavy network: macro-F1 gain over net_base | >= 0.01 | -0.129 | -0.139 | 0 of 6 | **no** |

## Method

1. About 20% of the flow groups of each dataset were set aside and their labels masked.
2. Nine adversarial settings and nine loss settings were trained on three seeds and compared on development flows.
3. The selection rules, written in advance, chose one setting for each gap.
4. All models were trained on six seeds. Thresholds were set on development flows, and everything was hashed.
5. The set-aside labels were opened once.

**G9 training.** In every epoch a search of 24 steps looks for the valid change of each attack flow that lowers its score most. The allowed size grows from 1.5 to 5 times over the first half of training. The loss adds these flows, a term that keeps their score near the original, and random sensor errors in every second epoch.

**G11 settings.** Fixed weights, more class loss, more generalization loss, uncertainty weighting, gradient-norm balancing, longer training, and removal of each extra loss.

## Files

| File | Content |
|---|---|
| [FINAL_GAP_MATRIX.csv](FINAL_GAP_MATRIX.csv) | Status and evidence of every gap |
| [FINAL_EXPERIMENT_RESULTS.csv](FINAL_EXPERIMENT_RESULTS.csv) | All final results |
| [FINAL_STATISTICAL_ANALYSIS.md](FINAL_STATISTICAL_ANALYSIS.md) | Intervals and tests |
| [FINAL_ROOT_CAUSE_ANALYSIS.md](FINAL_ROOT_CAUSE_ANALYSIS.md) | Why G5 and G11 failed |
| [FINAL_MODEL_COMPARISON.md](FINAL_MODEL_COMPARISON.md) | All models side by side |
| [FINAL_REPRODUCIBILITY_REPORT.md](FINAL_REPRODUCIBILITY_REPORT.md) | Steps, hashes and software |
| [FINAL_SCIENTIFIC_AUDIT.md](FINAL_SCIENTIFIC_AUDIT.md) | Audit and threats to validity |

![Error detection](results/xids/final/figures/g5_roc.png)

![Precision and recall of the flags](results/xids/final/figures/g5_precision_recall.png)

![Threshold sensitivity](results/xids/final/figures/g5_threshold.png)

![Explanation strength](results/xids/final/figures/g5_distribution.png)

![Robustness by attack strength](results/xids/final/figures/g9_strength.png)

![Training convergence](results/xids/final/figures/g11_convergence.png)

## Scope

The study is complete for CIC-IDS2017 and UNSW-NB15. Every claim is limited to these two datasets. The unsupported gaps are reported as negative findings.

**Outside this study (future work):**

1. A test on a network never used in this project, before any wider claim.
2. A new test for entropy as the error flag.
3. Training data from several networks for G1 and G11.

**Still to add to the paper:** authors, venue and its template.
