# Research gaps G1 to G11

CIC-IDS2017 and UNSW-NB15, seeds 11, 22 and 42. Calculated by `scripts/gaps_xids.py`.

**3 filled, 6 partly filled, 2 not filled.**

| ID | Updated research gap | Proposed architectural solution | Status | Result |
|---|---|---|---|---|
| G1 | Cross-dataset generalization | Source-trained domain-generalizable detection | Not filled | Zero-shot: CIC to UNSW catches at most 15.5% of attacks. UNSW to CIC beats the chosen tree model in 3 of 3 runs, but logistic regression in only 2 of 3. With 100 labels, adapted model: mean macro-F1 0.783 vs zero-shot 0.541 (E03). With 100 labels, adapted model: mean macro-F1 0.836 vs zero-shot 0.674 (E04). Adaptation helps but does not meet the strict pass mark (80% recall and 5% FPR in all runs). |
| G2 | Risk fusion reliability | Adaptive uncertainty, novelty and disagreement fusion | Not filled | The fused score is clearly better than the single signal chosen on source in 9 of 24 runs and clearly worse in 15. It helps from UNSW to CIC and hurts within a dataset. Tried against uncertainty alone, with no neighbour lookup or committee, since that signal fixed G6: clearly better in 10 of 24 runs and clearly worse in 13 (was 9 and 15 against the fit-time best single signal). Neither detector reaches the 9-of-12 pass mark this way either (4 and 6 of 12), so this does not fill G2. |
| G3 | Selective prediction | Feasibility-aware abstention | Filled | Automatic use is refused in cross-dataset runs, where no run met the limits. Within a dataset it is allowed in 10 of 12 runs, and 1 of those broke a limit (network, CIC → CIC, 10.5% missed). With a stricter internal target (7.0% instead of 10.0%), the same 10 of 12 runs are still accepted and none now breaks a limit. |
| G4 | Measurement robustness | Physically consistent perturbation evaluation | Filled | With 5% time error and up to 5% lost packets, these models stay within both limits in all within-dataset runs: Network, full loss. The other 7 models each miss a limit at least once. |
| G5 | SHAP reliability | Explanation fidelity, stability and sensitivity | Partly filled | Explanations pass additivity, deletion and random-label checks. After strong valid changes, LightGBM similarity is 0.903 on CIC and 0.698 on UNSW. Explanation strength does not reveal wrong decisions. |
| G6 | Computational efficiency | Risk-triggered explanations and caching | Partly filled | Mean time saved is 42.9% for tree models and 24.5% for the network, including risk scoring. 3 of 24 runs save half the time and also explain 80% of wrong decisions. A one-signal score (uncertainty only, no neighbour lookup or committee) passes 15 of 24 runs, up from 3 of 24, and all 12 within-dataset runs. Cross-dataset runs still mostly fail: UNSW to CIC explains most flows regardless (85.8%), so time saved stays low. |
| G7 | Data leakage prevention | Immutable partitions and provenance | Filled | No flow group is shared between partitions, all hashes match and 192 of 192 scores were recomputed from saved predictions. Near copies make up 70.1% of CIC and 91.5% of UNSW test flows; without them macro-F1 changes by +0.4 and -1.2 points. |
| G8 | Feature compatibility | Two-dataset semantic harmonization | Partly filled | Units and definitions match, but 8 of 13 features point toward attack in one dataset and toward normal in the other. |
| G9 | Black-box adversarial robustness | Controlled offline robustness evaluation | Partly filled | After strong changes the full network still catches 79.3% on CIC (11.7% without the extra losses) and 26.1% on UNSW (13.9% without). |
| G10 | Concept drift resilience | Temporal monitoring and controlled adaptation | Partly filled | Retraining raises LightGBM macro-F1 on later CIC days from 0.856 to 0.941. UNSW shows little drift and almost no gain. Retraining only after a PSI or ADWIN alarm stays within 0.3 macro-F1 points of retraining on every window, with alarms in 47.0% of CIC and 9.1% of UNSW windows. No pass mark was set in advance, so this does not change the status. |
| G11 | Robust optimization | Generalization-oriented model optimization | Partly filled | The joint loss improves robustness and explanation stability but costs 0.7 (CIC) and 1.9 (UNSW) macro-F1 points. Its generalization term gives no clear gain. |

- **G2, G3, G4, G6 and G7** have pass marks written before those experiments ran, in [xids_gaps.yaml](configs/xids_gaps.yaml). "Filled" means the pass mark was met.
- **G1, G5, G8, G9, G10 and G11** had no pass mark in advance. Their status is a reading of the results.
- **"Filled" is limited to these two datasets.** Both were used in this project before, so an independent dataset is still needed.

Details are in the [scientific report](FINAL_SCIENTIFIC_REPORT.md).
