# Final scientific audit

**4 verified, 3 partially verified, 4 unsupported, 0 blocked, 0 not implemented.** All 11 gaps are implemented. Implementation says the code exists and runs. Scientific status says whether the evidence supports the claim.

| ID | Gap | Implementation | Scientific status | Measured result |
| --- | --- | --- | --- | --- |
| G1 | Cross-dataset generalization | Complete | **Unsupported** | No variant (v1 to v6) passes. Best zero-shot network in the final study reaches macro-F1 0.629 from CIC to UNSW and catches 33.5% of attacks |
| G2 | Risk fusion reliability | Complete | **Unsupported** | Better in 9 and worse in 15 of 24 runs; on new seeds better in 7 and worse in 15 of 24. An earlier Filled status used a weaker comparator and was withdrawn |
| G3 | Selective prediction | Complete | **Verified** | 10 of 12 runs accepted, none breaks a limit, on the locked test and on fresh flows. The stricter 7% internal target was added after one run broke the limit |
| G4 | Measurement robustness | Complete | **Verified** | Met by the joint-loss network only; the other 7 models each miss a limit at least once |
| G5 | SHAP reliability | Complete | **Unsupported** | 9 of 24 limits met; only LightGBM on UNSW → UNSW meets all three |
| G6 | Computational efficiency | Complete | **Partially verified** | The one-signal rule passed all 12 within-dataset runs once and 11 of 12 when repeated; cross-dataset runs mostly fail (15, then 13, of 24 overall) |
| G7 | Data leakage prevention | Complete | **Verified** | No shared group, 192 of 192 scores recomputed, 22 final files unchanged. Flows that differ only in duration remain: 70.2% of CIC and 91.6% of UNSW test flows |
| G8 | Feature compatibility | Complete | **Partially verified** | Units and definitions match. log_duration alone passes, but it was chosen with labels of both datasets, so the zero-shot claim is not supported |
| G9 | Black-box adversarial robustness | Complete | **Verified** | 88.4% on CIC and 80.6% on UNSW, macro-F1 higher than the reference on both. Within-dataset only: 6.9% from CIC to UNSW |
| G10 | Concept drift resilience | Complete | **Partially verified** | Met once (0.6 points; 47.0% and 9.1% of windows) with a mark written after the results. Missed when the same mark was fixed first: UNSW with the network differs by 2.0 points |
| G11 | Robust optimization | Complete | **Unsupported** | 3 of 4 limits met; UNSW → CIC falls by 0.129 |

"Verified" means that a limit written before the test was met on these two datasets. It does not mean the claim holds on other networks.

**Revised claims (completion study):** 3 of 7 met: G5, G6, G11. They are narrower or different from the original gaps and do not change the statuses above.

| Gap | Revised claim | Result | Measured | Cost or limit |
| --- | --- | --- | --- | --- |
| G1 | 500 labelled flows from the new network are enough to catch at least 80% of attacks with at most 5% false alarms, in every run | not met | Recall is at least 96.4% in every run. 11 of 12 runs meet the false alarm limit; the highest is 5.11%. | Needs labels from the new network. Source data adds almost nothing: macro-F1 +0.002 over training on the 500 flows alone. |
| G2 | A risk score learned from ordinary source errors beats the best single signal in at least 75% of runs | not met | Clearly better in 30 of 48 runs, 62.5% for each detector. Within a dataset 20 of 24 are better and 0 worse. | Fails from CIC to UNSW: 1 of 12 better, 8 worse. |
| G5 | Prediction entropy, not explanation strength, flags wrong decisions within a dataset | **met** | All 12 limits met. AUROC 0.955 to 0.987; it flags 94.6% or more of wrong and at most 19.4% of correct decisions. | The signal is not an explanation. Across datasets 0 of 4 cases meet the limits. Most flags are false alarms, because errors are rare. |
| G6 | Within a dataset, explaining only alerts and uncertain flows halves the time and explains 80% of wrong decisions | **met** | All 24 runs pass. Smallest time saved 54.1%, smallest share of errors explained 97.4%. | No claim for a new network, where most flows look uncertain. |
| G8 | 100 labelled flows are enough to choose features that transfer better than all 13, in every run | not met | Clearly better in 9 of 12 runs: 6 of 6 from UNSW to CIC, 3 of 6 from CIC to UNSW. | From CIC to UNSW both versions catch almost no attacks (at most 0.3%). |
| G10 | Retraining only after an alarm stays within 0.01 macro-F1 of retraining on every window | not met | Three of four cases meet it. UNSW with the network misses by a gap of 0.020: no alarm was raised, but retraining would have helped. | The mark was the old one, this time fixed before the test. |
| G11 | One network trained with a joint loss over both networks and 500 labelled target flows gains on the new network without losing on its own | **met** | All limits met. New network: +0.283 (CIC to UNSW) and +0.238 (UNSW to CIC) macro-F1. Own network: +0.006 and +0.009. | Most of the gain comes from the labels: the joint loss adds +0.005 and +0.035 over a control with the same labels. Against a plain network trained equally long it loses 0.004 (CIC) and 0.017 (UNSW) on its own network. |

## Corrections to earlier claims

| Gap | Earlier claim | Correct result |
|---|---|---|
| G2 | Filled | Unsupported. The pass used novelty alone, a weaker comparator than the one in the locked mark |
| G8 | Filled, with no target label used | Partially verified. The feature was chosen with labels of both datasets |
| G9 | 82% and 41% of attacks kept by the old network | 79.3% and 26.1%. The earlier values were averages over several attacks |
| G10 | Filled | Partially verified. The mark was written after the results and was missed when fixed first |
| G11 | Retraining gives identical files | Not shown. The comparison used a backup that already held the retrained file |

## Threats to validity

- **The final test is not fully blind.** Both datasets were used in earlier studies of this project. The set-aside groups were untouched by the development of this study only.
- **Seeds are not new data.** All seeds draw from one pool.
- **Near copies.** 70.2% of CIC and 91.6% of UNSW final flows match a training flow in everything but duration. Without them the adversarial network scores 0.971 instead of 0.960 on CIC and 0.840 instead of 0.856 on UNSW.
- **Simulated attacks.** Changes were made to flow records, not to live traffic.
- **Controls added late.** The two 30-epoch controls were added after the development sweep and before the final test. They changed no limit and no selection.
- **Dataset quality.** CIC-IDS2017 has known labelling and flow-construction errors, and each dataset comes from one laboratory.

## Uncommitted files

The model backups, some models for seeds 33, 55 and 77, and many older result files are not in Git. They were left as they are. Nothing was deleted.
