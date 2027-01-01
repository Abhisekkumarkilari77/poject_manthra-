# Research gaps G1 to G11

CIC-IDS2017 and UNSW-NB15, seeds 11, 22 and 42. Calculated by `scripts/gaps_xids.py`.

**As first defined: 4 filled, 3 partly filled, 4 not filled.**
**By claim scope: 9 of 11 addressed** (4 as first defined, 4 narrower, 1 weak pass). G1 and G8 are open.
**Completion study: 3 of 7 revised claims filled** (G5, G6, G11). They are narrower or different from the original gaps and do not replace them.

## Original claims

| ID | Updated research gap | Proposed architectural solution | Status | Result |
|---|---|---|---|---|
| G1 | Cross-dataset generalization | Source-trained domain-generalizable detection | Not filled | Zero-shot: CIC to UNSW catches at most 15.5% of attacks. UNSW to CIC beats the chosen tree model in 3 of 3 runs, but logistic regression in only 2 of 3. With 100 labels, adapted model: mean macro-F1 0.783 vs zero-shot 0.541 (E03). With 100 labels, adapted model: mean macro-F1 0.836 vs zero-shot 0.674 (E04). Adaptation helps but does not meet the strict pass mark (80% recall and 5% FPR in all runs). |
| G2 | Risk fusion reliability | Adaptive uncertainty, novelty and disagreement fusion | Not filled | The fused score is clearly better than the single signal chosen on source in 9 of 24 runs and clearly worse in 15. It helps from UNSW to CIC and hurts within a dataset. Tried against uncertainty alone, with no neighbour lookup or committee, since that signal fixed G6: clearly better in 10 of 24 runs and clearly worse in 13 (was 9 and 15 against the fit-time best single signal). Neither detector reaches the 9-of-12 pass mark this way either (4 and 6 of 12), so uncertainty alone does not fill G2. Fused does beat novelty alone (12 and 11 of 12), but that is a weaker comparator picked after the locked test failed, so it does not count. On new seeds 33, 55 and 77 the locked comparison fails again: clearly better in 7 of 24 runs, clearly worse in 15. |
| G3 | Selective prediction | Feasibility-aware abstention | Filled | Automatic use is refused in cross-dataset runs, where no run met the limits. Within a dataset it is allowed in 10 of 12 runs, and 1 of those broke a limit (network, CIC → CIC, 10.5% missed). With a stricter internal target (7.0% instead of 10.0%), the same 10 of 12 runs are still accepted and none now breaks a limit. |
| G4 | Measurement robustness | Physically consistent perturbation evaluation | Filled | With 5% time error and up to 5% lost packets, these models stay within both limits in all within-dataset runs: Network, full loss. The other 7 models each miss a limit at least once. |
| G5 | SHAP reliability | Explanation fidelity, stability and sensitivity | Not filled | Explanations pass additivity, deletion and random-label checks. After strong valid changes, LightGBM similarity is 0.903 on CIC and 0.698 on UNSW. Explanation strength does not reveal wrong decisions. Final study: explanation strength should separate wrong from correct decisions with an AUROC of at least 0.80 in all 8 detector and direction pairs. It does so in 2 (range 0.34 to 0.96), and only LightGBM from UNSW to UNSW meets all three limits. |
| G6 | Computational efficiency | Risk-triggered explanations and caching | Partly filled | Mean time saved is 42.9% for tree models and 24.5% for the network, including risk scoring. 3 of 24 runs save half the time and also explain 80% of wrong decisions. A one-signal score (uncertainty only, no neighbour lookup or committee) passes 15 of 24 runs, up from 3 of 24, and all 12 within-dataset runs. Cross-dataset runs still mostly fail: UNSW to CIC explains most flows regardless (85.8%), so time saved stays low. A source-only trigger (predicted attack AND risk above the source threshold, configs/xids_gaps_v3.yaml) passes both limits in 1 of 12 runs for the baseline and 4 of 12 for the proposed detector, and explains only 44% and 66% of wrong decisions on average. The original OR rule passes both limits in 5 of 12 and 8 of 12 runs in the same rerun. That is 13 of 24 against 15 of 24 in the first run of the same rule, because the measured time varies between runs. No rule passes both limits in all 12 runs. |
| G7 | Data leakage prevention | Immutable partitions and provenance | Filled | No flow group is shared between partitions, all hashes match and 192 of 192 scores were recomputed from saved predictions. Near copies make up 70.1% of CIC and 91.5% of UNSW test flows; without them macro-F1 changes by +0.4 and -1.2 points. |
| G8 | Feature compatibility | Two-dataset semantic harmonization | Partly filled | Units and definitions match, but 8 of 13 features point toward attack in one dataset and toward normal in the other. Training on only the 5 features that agree improves UNSW to CIC macro-F1 by 0.17 to 0.25 in all 3 seeds, but does not improve CIC to UNSW, where both versions catch almost no attacks (the locked detectors do the same on seed 11). The five-feature set (configs/xids_harmonize.yaml) fails its pass mark. Keeping only log_duration gives a higher macro-F1 than all features in 6 of 6 runs (CIC to UNSW by about 0.02, UNSW to CIC by 0.23 to 0.35). This is not zero-shot evidence: both feature sets were chosen from attack AUCs computed with labels of both datasets, so target labels guided the choice. |
| G9 | Black-box adversarial robustness | Controlled offline robustness evaluation | Filled | After the strongest attack (strength 5, 200 score queries) the full network still catches 79.3% on CIC (11.7% without the extra losses) and 26.1% on UNSW (13.9% without). Final study: E01 adv_atk_pair: recall after the strongest attack 0.884 (limit >= 0.70, met); E01 adv_atk_pair: macro-F1 drop from net_full -0.012 (limit <= 0.01, met); E02 adv_atk_pair: recall after the strongest attack 0.806 (limit >= 0.70, met); E02 adv_atk_pair: macro-F1 drop from net_full -0.034 (limit <= 0.01, met). |
| G10 | Concept drift resilience | Temporal monitoring and controlled adaptation | Partly filled | Retraining raises LightGBM macro-F1 on later CIC days from 0.856 to 0.941. UNSW shows little drift and almost no gain. Post-hoc pass mark, set after these results: retraining only after a PSI or ADWIN alarm stays within 0.6 macro-F1 points of retraining on every window, with alarms in 47.0% of CIC and 9.1% of UNSW windows. The same mark was fixed before the completion study and failed there: Three of four cases meet it. UNSW with the network misses by a gap of 0.020: no alarm was raised, but retraining would have helped. |
| G11 | Robust optimization | Generalization-oriented model optimization | Not filled | The joint loss improves robustness and explanation stability but costs 0.7 (CIC) and 1.9 (UNSW) macro-F1 points. Its generalization term gives no clear gain. Final study: E01 within_long: macro-F1 loss from net_base -0.011 (limit <= 0.01, met); E02 within_long: macro-F1 loss from net_base -0.024 (limit <= 0.01, met); E03 within_long: macro-F1 gain over net_base 0.151 (limit >= 0.01, met); E04 within_long: macro-F1 gain over net_base -0.129 (limit >= 0.01, missed). |

## Revised claims (completion study)

| ID | Revised claim | Result | Measured | Cost or limit |
|---|---|---|---|---|
| G1 | 500 labelled flows from the new network are enough to catch at least 80% of attacks with at most 5% false alarms, in every run | Not met | Recall is at least 96.4% in every run. 11 of 12 runs meet the false alarm limit; the highest is 5.11%. | Needs labels from the new network. Source data adds almost nothing: macro-F1 +0.002 over training on the 500 flows alone. |
| G2 | A risk score learned from ordinary source errors beats the best single signal in at least 75% of runs | Not met | Clearly better in 30 of 48 runs, 62.5% for each detector. Within a dataset 20 of 24 are better and 0 worse. | Fails from CIC to UNSW: 1 of 12 better, 8 worse. |
| G5 | Prediction entropy, not explanation strength, flags wrong decisions within a dataset | Filled (revised claim) | All 12 limits met. AUROC 0.955 to 0.987; it flags 94.6% or more of wrong and at most 19.4% of correct decisions. | The signal is not an explanation. Across datasets 0 of 4 cases meet the limits. Most flags are false alarms, because errors are rare. |
| G6 | Within a dataset, explaining only alerts and uncertain flows halves the time and explains 80% of wrong decisions | Filled (revised claim) | All 24 runs pass. Smallest time saved 54.1%, smallest share of errors explained 97.4%. | No claim for a new network, where most flows look uncertain. |
| G8 | 100 labelled flows are enough to choose features that transfer better than all 13, in every run | Not met | Clearly better in 9 of 12 runs: 6 of 6 from UNSW to CIC, 3 of 6 from CIC to UNSW. | From CIC to UNSW both versions catch almost no attacks (at most 0.3%). |
| G10 | Retraining only after an alarm stays within 0.01 macro-F1 of retraining on every window | Not met | Three of four cases meet it. UNSW with the network misses by a gap of 0.020: no alarm was raised, but retraining would have helped. | The mark was the old one, this time fixed before the test. |
| G11 | One network trained with a joint loss over both networks and 500 labelled target flows gains on the new network without losing on its own | Filled (revised claim) | All limits met. New network: +0.283 (CIC to UNSW) and +0.238 (UNSW to CIC) macro-F1. Own network: +0.006 and +0.009. | Most of the gain comes from the labels: the joint loss adds +0.005 and +0.035 over a control with the same labels. Against a plain network trained equally long it loses 0.004 (CIC) and 0.017 (UNSW) on its own network. |

These claims, limits and methods were fixed in [xids_completion.yaml](configs/xids_completion.yaml) before the test. Predictions were hashed first, and the labels were opened once. The test flows belong to the same two datasets, in groups that the final study never scored. Studies before the final one may have used some of them. A missed claim was not tuned and tested again.

## Exploratory follow-up (recovery study)

New methods for the four open gaps, tested on development flows only. **A target met here does not fill a gap:** all test labels are already opened, so nothing can confirm it. Rules are in [xids_recovery_v1.yaml](configs/xids_recovery_v1.yaml), details in the [report](results/xids/recovery_v1/reports/FINAL_IMPLEMENTATION_REPORT.md).

| Gap | Development target | Result on outer groups | What limits it |
| --- | --- | --- | --- |
| G1 | met | 12 of 12 runs with 500 flows labelled as they come. Recall at least 85.8%, false alarms at most 4.7%. | Without test flows that copy a labelled flow in all but duration, 6 of 12 runs pass; from CIC to UNSW false alarms rise to 6.1%. Source data adds little: macro-F1 0.871 against 0.870 for the labelled flows alone. |
| G10 | met | Within 0.002 macro-F1 of retraining on every window, with alarms in 22.0% (CIC) and 45.5% (UNSW) of windows. | Retraining on every second window does as well (0.001), so the detector shows no advantage over a schedule. The old detector also passes on these flows (0.008). Only 61.1% of useful retraining moments are caught (target 80%). |
| G2 | missed | Better than both comparators in 33 of 48 runs; 36 are needed. One detector wins only 9 of 24, and CIC to UNSW wins 6 of 12. | It wins 37 runs against the original comparator. The gap comes from LightGBM, whose uncertainty or a signal picked with the same labels is already as good. |
| G8 | met | Chosen features beat all 13 in 12 of 12 runs under the original rule. | Not a usable detector: recall is 9.4% from CIC to UNSW, and false alarms reach 56.1%. With the same 100 labels, training on all 13 features scores macro-F1 0.803 against 0.531, and there choosing features only hurts. |

## External tests on other networks

Four one-time tests, each with its own pass marks, locked before that network's labels were read. A gap passes only if both test sets (near copies removed and kept) pass. They change no status above.

| Gap | 5G-NIDD (25 December) | IoT-23 (27 December) | ToN-IoT (27 December) | HIKARI-2021 (27 December) |
|---|---|---|---|---|
| G1 | Not confirmed (0 of 12 runs) | Not confirmed (0 of 6 on both test sets) | Not tested | Not confirmed (recall 0.20 and 0.19 against 0.80) |
| G2 | Confirmed for a narrower claim (10 and 12 of 12 runs) | Not tested | Not tested | Not tested |
| G5 | Not tested | Not confirmed (0 of 6; 3 of 6 with near copies) | Not tested | Not tested |
| G6 | Not tested | Not confirmed (0 of 6; 6 of 6 with near copies) | Not confirmed (5 of 6; 6 of 6 with near copies) | Not tested |
| G8 | Not confirmed (0 of 12 runs) | Not confirmed (5 of 12; 11 of 12 with near copies) | Not confirmed (10 of 12 on both test sets) | Not confirmed (5 of 12; 6 of 12 with near copies) |
| G10 | Not tested | Mark met, but never retraining meets it too | Not confirmed (limit missed by both models) | Not tested |
| G11 | Not tested | Not confirmed (0 of 6 on both test sets) | Not tested | Not tested |

**Not a fifth dataset.** A separate test used 1,000 labelled flows of the new network, drawn from CIC-IDS2017 and UNSW-NB15 themselves, which are not new data. G5 and G6 were run in both directions with six seeds and two detectors, and each run had to meet all limits. G5 (wrong decisions flagged, with SHAP signals) met them in 14 of 24 runs, and G6 (40% of flows explained) in 16 of 24. Both are not met. Status is unchanged. The narrower within-dataset claims stand. See [Section VI-N of the paper](docs/PAPER_IEEE_PROVISIONAL.pdf) and [results/g5_g6_v2/report.md](results/g5_g6_v2/report.md).

**G1 and G8 with five source networks (27 December, plan approved first).** Each of the four networks above took a turn as the new network. The detector trained on the five others and 500 labelled flows of the new one. To go on to the final 12 runs on CIC-IDS2017 and UNSW-NB15, three of the four networks had to meet the limits. **None did, for G1 or for G8**, so those runs were not made. Mean recall for G1 was 0.20 to 0.76 (0.80 needed). The chosen features lowered macro-F1 on every network, by 0.018 to 0.118. Status is unchanged: both stay open. The four networks were used for training and method choice here, so they can no longer be independent tests. See [Section VI-O of the paper](docs/PAPER_IEEE_PROVISIONAL.pdf) and the [report](results/g1g8_v2/c2/REPORT.md).

**G1 and G8 with richer inputs (27 December, plan approved first).** 20 more inputs were tried (packet sizes, times between packets, TCP flags). Only 8 were measured alike by both flow programs, exactly the minimum the plan required. The first check kept 4; a coding error in the UDP header size was then corrected, with the limits unchanged. The detector trained on CIC-IDS2017, UNSW-NB15 and 500 labelled flows of HIKARI-2021. **Both gaps missed their limits there**: G1 recall was 0.231 (0.80 needed) with 0.036 false alarms, and the chosen inputs changed macro-F1 by -0.005 (more than +0.01 needed). The final 12 runs were not made and no unused network was opened. Status is unchanged: both stay open. See [Section VI-P of the paper](docs/PAPER_IEEE_PROVISIONAL.pdf) and the [report](results/g1g8_v2/c3/REPORT.md).

**G1 with more labels and traffic history (28 and 29 December, each locked first).** Three short studies on networks used before, so this is development evidence. The threshold was set on the scored flows, so recall is an upper limit. (1) With the 13 inputs and up to 40,000 labels, 5G-NIDD reached 0.700 and HIKARI-2021 0.495 (0.75 needed), and the study stopped. (2) 12 more inputs count what the sender, the receiver and the pair did in the last 5 to 30 minutes. IoT-23 reached 0.876, but 5G-NIDD only 0.462 (0.80 needed), and the study stopped. (3) With these counts and 2,000 labels, ToN-IoT, IoT-23 and 5G-NIDD met the mark. **This is only a weak pass**: on ToN-IoT, remembering which hosts attacked works as well, 2 of 6 runs on IoT-23 stayed below 0.80, and the labels came from the whole recording. Spread labels were no better than random ones. Status is unchanged. See Section VI-Q of the [paper](docs/PAPER_IEEE_PROVISIONAL.pdf) and the reports ([1](advanced_g1_g8/results/REPORT.md), [2](context_g1_g8/results/REPORT.md), [3](label_choice_g1/results/REPORT.md)).

**G1 with labels in time order (29 December, one run, locked first).** On CIC-IDS2017 and UNSW-NB15, each run had up to 2,000 labels, and each label arrived one hour after its flow had ended. All 12 runs had to meet the limits. **1 of 12 did.** Recall was at least 0.989 in every run, but false alarms were 0.064 to 0.078 on CIC and 0.023 to 0.065 on UNSW (0.05 allowed). For comparison only, labels from the whole period passed 12 of 12, but a detector in use would not have them. Status is unchanged: G1 stays open. G8 was not tested here, and the reserved network (InSDN) was not opened. See Section VI-R of the [paper](docs/PAPER_IEEE_PROVISIONAL.pdf) and the [report](time_order_g1/results/REPORT.md).

- **G2** passed on 5G-NIDD only for the network model, with 500 labels from that network.
- **G10** shows no benefit: the mark was met on IoT-23, where never retraining also met it, and missed on ToN-IoT.
- ToN-IoT was not new to the project. An earlier three-dataset phase trained and tested on it, although this study had not read its labels.
- IoT-23 and 5G-NIDD were used as sources in the later tests. All four label sets are now used.
- HIKARI-2021 used easier marks for G1 and G8, chosen after seeing the earlier results. Both were still missed. It has no timestamps, so G10 was not tested.

Reports: [5G-NIDD](results/final_gap_campaign/nidd_score_20261225/FINAL_SCIENTIFIC_REPORT.md), [IoT-23](results/final_gap_campaign/iot23_score_20261227/FINAL_SCIENTIFIC_REPORT.md), [ToN-IoT](results/final_gap_campaign/toniot_score_20261227/FINAL_SCIENTIFIC_REPORT.md), [HIKARI-2021](results/final_gap_campaign/hikari_score_20261227/FINAL_SCIENTIFIC_REPORT.md).

## Status by scope

Nine of eleven gaps are addressed: four as first defined, four under narrower claims and one weakly. G1 and G8 are open. The narrower claims were chosen after earlier results were known. This summary does not change the statuses above.

| Gap | Status by scope |
|---|---|
| G1 | Open |
| G2 | Filled, narrower claim: network model on 5G-NIDD with 500 labels |
| G3 | Filled as first defined (within a dataset) |
| G4 | Filled as first defined (joint-loss network) |
| G5 | Filled, narrower claim: entropy, not SHAP, within a dataset |
| G6 | Filled, narrower claim: within a dataset |
| G7 | Filled as first defined |
| G8 | Open |
| G9 | Filled as first defined (within a dataset) |
| G10 | Weak pass: IoT-23 only, where never retraining passes too |
| G11 | Filled, narrower claim: with 500 labels of the new network |

## Notes

- **G2, G3, G4, G6 and G7** have pass marks written before those experiments ran, in [xids_gaps.yaml](configs/xids_gaps.yaml). "Filled" means the pass mark was met.
- **G5, G9 and G11** are judged by the final study on set-aside flow groups, with limits, models and thresholds fixed first in [xids_final.yaml](configs/xids_final.yaml).
- **G1** failed the locked mark in [xids_adapt.yaml](configs/xids_adapt.yaml). **G8** has no valid pass, because its features were chosen with labels of both datasets. **G10** met a mark written after its results, then missed the same mark when it was fixed first.
- **"Filled" is limited to these two datasets.** Claims about other networks rest only on the external tests above. Both datasets were used in this project before.

The scientific class of each gap is in [FINAL_GAP_MATRIX.csv](FINAL_GAP_MATRIX.csv) and [FINAL_SCIENTIFIC_AUDIT.md](FINAL_SCIENTIFIC_AUDIT.md). The earlier study is in the [scientific report](FINAL_SCIENTIFIC_REPORT.md).
