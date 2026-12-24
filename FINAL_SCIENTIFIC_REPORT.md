# Final scientific report: two-dataset QACS-IDS

24 December 2026. Datasets: CIC-IDS2017 and UNSW-NB15. Seeds: 11, 22, 42. Every table is calculated by `scripts/report_xids.py` from `results/xids/summary`.

## Main answer

- **Training on CIC and testing on UNSW fails** for every model tested.
- **Training on UNSW and testing on CIC works partly.** The network beats the tree models, but plain logistic regression does about as well.
- **Robust training works within one dataset.** On CIC the network keeps most of its detections under strong changes. On UNSW it improves but stays weak.
- **Retraining repairs the drift on CIC.** UNSW shows little drift, and retraining gives almost no benefit there.
- **The joint loss makes explanations more stable**, at a small cost in clean accuracy.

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

G2, G3, G4, G6 and G7 had pass marks written before those experiments ran, in [xids_gaps.yaml](configs/xids_gaps.yaml). The other six had none, so their status is a reading of the numbers made after seeing them.

## Method

| Step | Choice |
|---|---|
| Features | 13 features from duration, packets, IP bytes and protocol, with one definition for both datasets |
| Cleaning | TCP and UDP only. At most 20 copies of an identical flow |
| Split | 60/20/20 by group of identical flows, so no identical flow is in two parts |
| Sizes | 40,000 training, 20,000 validation and 40,000 test flows |
| Selection | Baselines by source validation macro-F1. Network variant by source AUC on held-out attack types |
| Threshold | Best source macro-F1 on validation flows not used for calibration |
| Protection | Models and protocol were hashed before the final evaluation read any label |

The protocol is in [EXPERIMENTAL_PROTOCOL.md](EXPERIMENTAL_PROTOCOL.md) and [xids.yaml](configs/xids.yaml).

## G8: shared features

| Feature | KS distance | Attack AUC, CIC | Attack AUC, UNSW | Direction flips |
|---|---|---|---|---|
| `log_duration` | 0.30 | 0.76 | 0.74 | no |
| `log_fwd_packets` | 0.67 | 0.70 | 0.26 | yes |
| `log_bwd_packets` | 0.70 | 0.60 | 0.22 | yes |
| `log_fwd_bytes` | 0.63 | 0.66 | 0.30 | yes |
| `log_bwd_bytes` | 0.52 | 0.71 | 0.20 | yes |
| `fwd_mean_size` | 0.18 | 0.46 | 0.52 | yes |
| `bwd_mean_size` | 0.23 | 0.73 | 0.20 | yes |
| `log_packet_rate` | 0.44 | 0.21 | 0.14 | no |
| `log_byte_rate` | 0.49 | 0.32 | 0.13 | no |
| `fwd_packet_share` | 0.50 | 0.52 | 0.81 | no |
| `fwd_byte_share` | 0.34 | 0.27 | 0.75 | yes |
| `no_reply` | 0.08 | 0.57 | 0.55 | no |
| `is_udp` | 0.34 | 0.24 | 0.50 | yes |

Attack AUC above 0.5 means larger values point toward attack. Where the two datasets sit on opposite sides of 0.5, a rule learned on one is wrong on the other. Values close to 0.5, such as forward mean size, carry little signal either way. Matching the units does not remove this problem, because the attacks themselves differ. CIC also has almost no UDP attacks (one after cleaning), while 4.4% of UNSW UDP flows are attacks.

| LightGBM inputs | CIC → CIC | UNSW → UNSW | CIC → UNSW | UNSW → CIC |
|---|---|---|---|---|
| lightgbm | 0.989 | 0.907 | 0.489 | 0.392 |
| without bytes | 0.955 | 0.882 | 0.490 | 0.385 |
| without duration | 0.979 | 0.899 | 0.489 | 0.376 |
| without protocol | 0.989 | 0.909 | 0.492 | 0.416 |
| without direction | 0.989 | 0.907 | 0.489 | 0.455 |

Removing byte features hurts most within a dataset. No removal makes transfer from CIC to UNSW work.

## G1: detection within and across datasets

Each cell is macro-F1 / attack recall / false positive rate, averaged over seeds.

| Model | CIC → CIC | UNSW → UNSW | CIC → UNSW | UNSW → CIC |
|---|---|---|---|---|
| Logistic Regression | 0.949 / 88.3% / 0.9% | 0.771 / 73.1% / 3.7% | 0.491 / 0.2% / 0.1% | 0.589 / 93.9% / 42.7% |
| Decision Tree | 0.986 / 97.1% / 0.3% | 0.897 / 87.2% / 1.3% | 0.506 / 1.8% / 0.1% | 0.364 / 15.3% / 44.8% |
| Random Forest | 0.989 / 97.6% / 0.2% | 0.909 / 92.4% / 1.4% | 0.489 / 0.0% / 0.0% | 0.392 / 5.2% / 28.2% |
| XGBoost | 0.989 / 97.7% / 0.3% | 0.908 / 88.9% / 1.2% | 0.489 / 0.0% / 0.1% | 0.368 / 0.6% / 31.2% |
| LightGBM | 0.989 / 97.3% / 0.2% | 0.907 / 85.0% / 1.0% | 0.489 / 0.0% / 0.1% | 0.392 / 22.3% / 41.4% |
| Network, plain | 0.959 / 92.4% / 1.2% | 0.856 / 86.6% / 2.2% | 0.480 / 1.2% / 5.7% | 0.596 / 66.3% / 31.9% |
| Network + robustness | 0.953 / 90.6% / 1.2% | 0.837 / 83.0% / 2.5% | 0.507 / 15.0% / 7.9% | 0.649 / 58.2% / 19.6% |
| Network, full loss | 0.951 / 90.5% / 1.3% | 0.837 / 83.4% / 2.5% | 0.501 / 15.5% / 9.9% | 0.632 / 60.6% / 22.4% |

A macro-F1 near 0.49 on UNSW means the model calls nearly everything normal.

ROC-AUC does not depend on the threshold:

| Model | CIC → CIC | UNSW → UNSW | CIC → UNSW | UNSW → CIC |
|---|---|---|---|---|
| Logistic Regression | 0.979 | 0.965 | 0.755 | 0.872 |
| Decision Tree | 0.993 | 0.966 | 0.506 | 0.325 |
| Random Forest | 0.999 | 0.996 | 0.699 | 0.411 |
| XGBoost | 0.999 | 0.996 | 0.636 | 0.332 |
| LightGBM | 0.999 | 0.996 | 0.565 | 0.413 |
| Network, plain | 0.995 | 0.987 | 0.628 | 0.718 |
| Network + robustness | 0.994 | 0.983 | 0.662 | 0.754 |
| Network, full loss | 0.993 | 0.983 | 0.661 | 0.818 |

| Direction | Seed | Chosen network | Chosen baseline | Macro-F1 gain [95% interval] | Against the best baseline on this test |
|---|---|---|---|---|---|
| CIC → CIC | 11 | Network, full loss | LightGBM | -0.043 [-0.047, -0.040] | Random Forest: -0.043 |
| CIC → CIC | 22 | Network, full loss | LightGBM | -0.039 [-0.042, -0.036] | LightGBM: -0.039 |
| CIC → CIC | 42 | Network, full loss | LightGBM | -0.032 [-0.034, -0.029] | XGBoost: -0.032 |
| UNSW → UNSW | 11 | Network + robustness | XGBoost | -0.064 [-0.074, -0.054] | Random Forest: -0.068 |
| UNSW → UNSW | 22 | Network, plain | Random Forest | -0.055 [-0.062, -0.048] | XGBoost: -0.057 |
| UNSW → UNSW | 42 | Network, plain | XGBoost | -0.052 [-0.058, -0.046] | Random Forest: -0.053 |
| CIC → UNSW | 11 | Network, full loss | LightGBM | -0.001 [-0.004, +0.003] | Decision Tree: -0.013 |
| CIC → UNSW | 22 | Network, full loss | LightGBM | -0.008 [-0.013, -0.004] | Decision Tree: -0.018 |
| CIC → UNSW | 42 | Network, full loss | LightGBM | +0.044 [+0.038, +0.051] | Decision Tree: +0.014 |
| UNSW → CIC | 11 | Network + robustness | XGBoost | +0.257 [+0.251, +0.264] | Logistic Regression: +0.037 |
| UNSW → CIC | 22 | Network, plain | Random Forest | +0.305 [+0.298, +0.311] | Logistic Regression: +0.090 |
| UNSW → CIC | 42 | Network, plain | XGBoost | +0.085 [+0.081, +0.090] | Logistic Regression: -0.153 |

The interval covers sampling of test flows, not variation between training runs. With three seeds, the seed-to-seed spread is the better guide. For UNSW to CIC it is large.

**Separate test with unlabelled target flows.** Here the network's feature scaling uses unlabelled flows from the target. This is adaptation, not zero-shot transfer. The result changes from seed to seed, so it is not a reliable fix.

| Direction | Seed | Network | Zero-shot macro-F1 | With unlabelled target flows | Attack recall | False positives |
|---|---|---|---|---|---|---|
| CIC → UNSW | 11 | Network, full loss | 0.489 | 0.493 | 11.6% | 11.1% |
| CIC → UNSW | 22 | Network, full loss | 0.480 | 0.526 | 12.4% | 5.9% |
| CIC → UNSW | 42 | Network, full loss | 0.534 | 0.516 | 17.2% | 9.7% |
| UNSW → CIC | 11 | Network + robustness | 0.623 | 0.779 | 45.5% | 0.7% |
| UNSW → CIC | 22 | Network, plain | 0.675 | 0.549 | 11.1% | 1.8% |
| UNSW → CIC | 42 | Network, plain | 0.441 | 0.554 | 16.3% | 6.5% |

## G9: robustness to black-box changes

Attackers may only slow a flow, add forward packets or pad them. Mild means up to 1.5 times and strong up to 5 times. Cells show the share of 300 attacks still caught.

| Direction | Model | Caught before | Mild, transfer | Mild, score | Strong, transfer | Strong, decision | Strong, score |
|---|---|---|---|---|---|---|---|
| CIC → CIC | LightGBM | 97.6% | 73.3% | 72.8% | 74.1% | 70.4% | 70.3% |
| CIC → CIC | LightGBM, defended | 96.6% | 89.6% | 87.8% | 90.1% | 86.6% | 84.7% |
| CIC → CIC | Network, plain | 92.6% | 83.7% | 65.9% | 70.4% | 14.4% | 11.7% |
| CIC → CIC | Network, full loss | 91.3% | 88.2% | 85.1% | 87.0% | 80.3% | 79.3% |
| UNSW → UNSW | LightGBM | 85.6% | 60.0% | 20.8% | 42.4% | 9.6% | 9.3% |
| UNSW → UNSW | LightGBM, defended | 85.6% | 72.9% | 34.7% | 65.2% | 16.6% | 17.6% |
| UNSW → UNSW | Network, plain | 86.6% | 75.6% | 53.2% | 45.2% | 12.8% | 13.9% |
| UNSW → UNSW | Network, full loss | 83.0% | 78.6% | 64.0% | 65.1% | 28.8% | 26.1% |
| CIC → UNSW | LightGBM | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| CIC → UNSW | LightGBM, defended | 0.1% | 0.1% | 0.1% | 0.1% | 0.1% | 0.1% |
| CIC → UNSW | Network, plain | 1.1% | 0.3% | 0.0% | 0.1% | 0.0% | 0.0% |
| CIC → UNSW | Network, full loss | 14.7% | 11.6% | 8.1% | 8.0% | 1.8% | 1.8% |
| UNSW → CIC | LightGBM | 22.0% | 13.3% | 0.9% | 9.1% | 0.7% | 0.7% |
| UNSW → CIC | LightGBM, defended | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| UNSW → CIC | Network, plain | 65.9% | 63.0% | 52.3% | 64.6% | 51.2% | 51.4% |
| UNSW → CIC | Network, full loss | 60.8% | 57.7% | 53.7% | 55.3% | 43.6% | 42.3% |

Defended LightGBM catches the most attacks on CIC after strong changes. The full network does best on UNSW. The search is random, so a stronger search could evade more. These are edited flow records, not live network attacks.

## G10: drift

Macro-F1 on 12 later windows. Updates use 10% of labels, from past windows only.

| Dataset | Model | Earlier days | No update | Recalibrate | Retrain every window | Retrain on alarm |
|---|---|---|---|---|---|---|
| CIC | LightGBM | 0.993 | 0.856 | 0.850 | 0.941 | 0.938 |
| CIC | Network, full loss | 0.952 | 0.791 | 0.842 | 0.913 | 0.912 |
| UNSW | LightGBM | 0.911 | 0.890 | 0.888 | 0.892 | 0.898 |
| UNSW | Network, full loss | 0.807 | 0.815 | 0.826 | 0.828 | 0.827 |

On CIC the error jumps on Friday afternoon, when port scans and DDoS begin. PSI, ADWIN and the relation measure all react. Recalibration does not help because the model ranks the new attacks wrongly. Retraining does. Retraining only on an alarm works almost as well as retraining every window.

This drift is mainly new attack types and a higher attack share. The data cannot separate that from a true change in the meaning of the same traffic. "Earlier days" uses a random split of those days, so it is slightly optimistic.

## G5: explanations

| Direction | Model | Cosine, noise | Cosine, strong change | Top-3 overlap, strong change | Cosine to random-label model | Score change, top 3 / random 3 removed |
|---|---|---|---|---|---|---|
| CIC → CIC | LightGBM | 0.998 | 0.903 | 0.766 | 0.019 | 7.4 / 3.4 |
| CIC → CIC | LightGBM, defended | 1.000 | 0.985 | 0.883 | 0.025 | 8.1 / 2.8 |
| CIC → CIC | Network, plain | 1.000 | 0.946 | 0.830 | 0.189 | 12.2 / 4.8 |
| CIC → CIC | Network, full loss | 1.000 | 0.986 | 0.892 | 0.213 | 12.3 / 5.3 |
| UNSW → UNSW | LightGBM | 0.983 | 0.698 | 0.629 | -0.050 | 7.5 / 3.8 |
| UNSW → UNSW | LightGBM, defended | 0.999 | 0.925 | 0.879 | -0.024 | 8.5 / 3.2 |
| UNSW → UNSW | Network, plain | 1.000 | 0.765 | 0.674 | 0.155 | 8.0 / 2.8 |
| UNSW → UNSW | Network, full loss | 1.000 | 0.848 | 0.738 | 0.189 | 5.5 / 2.0 |
| CIC → UNSW | LightGBM | 1.000 | 0.917 | 0.791 | 0.095 | 2.6 / 1.4 |
| CIC → UNSW | LightGBM, defended | 1.000 | 0.986 | 0.930 | 0.081 | 3.6 / 1.7 |
| CIC → UNSW | Network, plain | 1.000 | 0.969 | 0.866 | -0.028 | 3.8 / 2.0 |
| CIC → UNSW | Network, full loss | 1.000 | 0.990 | 0.907 | -0.006 | 6.5 / 2.4 |
| UNSW → CIC | LightGBM | 0.998 | 0.787 | 0.651 | -0.198 | 9.0 / 4.3 |
| UNSW → CIC | LightGBM, defended | 0.999 | 0.916 | 0.832 | -0.144 | 8.2 / 3.6 |
| UNSW → CIC | Network, plain | 1.000 | 0.903 | 0.791 | 0.094 | 6.1 / 2.3 |
| UNSW → CIC | Network, full loss | 1.000 | 0.945 | 0.843 | 0.221 | 4.8 / 1.9 |

SHAP values add up to the model score exactly, and removing the top three features moves the score more than removing random ones. Small timing noise barely changes explanations. Strong valid changes do. Explanation strength is similar for right and wrong decisions, so a strong explanation is not evidence that a decision is right.

## G11: joint loss, one part at a time

| Direction | Loss | Macro-F1 | ROC-AUC | Caught before | Caught after 50 queries | Explanation cosine |
|---|---|---|---|---|---|---|
| CIC → CIC | Network, plain | 0.959 | 0.995 | 92.2% | 12.2% | 0.942 |
| CIC → CIC | Network + explanation | 0.958 | 0.995 | 90.8% | 12.8% | 0.980 |
| CIC → CIC | Network, full loss | 0.951 | 0.993 | 89.9% | 79.1% | 0.985 |
| CIC → CIC | Network + generalization | 0.957 | 0.995 | 90.4% | 13.1% | 0.943 |
| CIC → CIC | Network + gen. + rob. | 0.952 | 0.994 | 88.3% | 75.3% | 0.964 |
| CIC → CIC | Network + robustness | 0.953 | 0.994 | 90.0% | 80.6% | 0.964 |
| UNSW → UNSW | Network, plain | 0.856 | 0.987 | 85.7% | 17.3% | 0.772 |
| UNSW → UNSW | Network + explanation | 0.855 | 0.986 | 84.0% | 18.2% | 0.853 |
| UNSW → UNSW | Network, full loss | 0.837 | 0.983 | 81.7% | 32.0% | 0.855 |
| UNSW → UNSW | Network + generalization | 0.854 | 0.986 | 84.3% | 19.3% | 0.765 |
| UNSW → UNSW | Network + gen. + rob. | 0.837 | 0.983 | 81.8% | 28.7% | 0.799 |
| UNSW → UNSW | Network + robustness | 0.837 | 0.983 | 81.1% | 29.3% | 0.801 |
| CIC → UNSW | Network, plain | 0.480 | 0.628 | 0.8% | 0.0% | 0.968 |
| CIC → UNSW | Network + explanation | 0.480 | 0.576 | 0.8% | 0.0% | 0.990 |
| CIC → UNSW | Network, full loss | 0.501 | 0.661 | 15.3% | 2.7% | 0.991 |
| CIC → UNSW | Network + generalization | 0.482 | 0.610 | 0.6% | 0.0% | 0.969 |
| CIC → UNSW | Network + gen. + rob. | 0.503 | 0.666 | 14.9% | 2.6% | 0.977 |
| CIC → UNSW | Network + robustness | 0.507 | 0.662 | 14.7% | 1.6% | 0.977 |
| UNSW → CIC | Network, plain | 0.596 | 0.718 | 63.8% | 52.0% | 0.893 |
| UNSW → CIC | Network + explanation | 0.629 | 0.790 | 67.0% | 61.7% | 0.939 |
| UNSW → CIC | Network, full loss | 0.632 | 0.818 | 59.0% | 44.2% | 0.942 |
| UNSW → CIC | Network + generalization | 0.610 | 0.766 | 64.3% | 55.4% | 0.887 |
| UNSW → CIC | Network + gen. + rob. | 0.651 | 0.781 | 57.8% | 20.6% | 0.919 |
| UNSW → CIC | Network + robustness | 0.649 | 0.754 | 56.4% | 13.7% | 0.920 |

The robustness part drives the robustness gain, and the explanation part drives explanation similarity. The generalization part does not give a clear gain by itself. This table was added after the first results were seen. It changed no model and selected nothing.

## G2: risk fusion

The fused score combines uncertainty, novelty (distance to training flows) and disagreement between models. Its weights were learned on source attack families that the models had not seen. Values are the area under the risk-coverage curve, so lower is better.

| Direction | Detector | Error | Uncertainty | Novelty | Disagreement | Equal weights | Fused | Fused clearly better |
|---|---|---|---|---|---|---|---|---|
| CIC → CIC | Tree baseline | 0.6% | 0.000 | 0.009 | 0.000 | 0.001 | 0.001 | 0 of 3 |
| CIC → CIC | Network | 2.6% | 0.002 | 0.030 | 0.001 | 0.003 | 0.003 | 0 of 3 |
| UNSW → UNSW | Tree baseline | 1.6% | 0.000 | 0.002 | 0.001 | 0.001 | 0.000 | 0 of 3 |
| UNSW → UNSW | Network | 2.8% | 0.001 | 0.004 | 0.001 | 0.001 | 0.001 | 1 of 3 |
| CIC → UNSW | Tree baseline | 4.2% | 0.041 | 0.054 | 0.015 | 0.028 | 0.026 | 1 of 3 |
| CIC → UNSW | Network | 13.0% | 0.037 | 0.106 | 0.029 | 0.032 | 0.037 | 1 of 3 |
| UNSW → CIC | Tree baseline | 43.6% | 0.255 | 0.258 | 0.211 | 0.214 | 0.223 | 3 of 3 |
| UNSW → CIC | Network | 31.2% | 0.166 | 0.253 | 0.200 | 0.164 | 0.188 | 3 of 3 |

Fusion misses its pass mark. Within a dataset, uncertainty or disagreement alone is already very good, and novelty adds noise. From UNSW to CIC fusion beats the signal chosen on source, but equal weights do better still. The learned weights are therefore not the reason for the gain.

## G3: feasibility-aware abstention

The policy allows automatic decisions only if source flows show that misses stay under 10% and false alarms under 5%, and if at most 10% of unlabelled target flows look unfamiliar.

| Direction | Detector | Unfamiliar flows | Automatic use allowed | Coverage | Missed attacks | False alarms | Limits really met |
|---|---|---|---|---|---|---|---|
| CIC → CIC | Tree baseline | 4.9% | 3 of 3 | 100.0% | 2.7% | 0.2% | 3 of 3 |
| CIC → CIC | Network | 4.9% | 3 of 3 | 99.5% | 9.0% | 1.2% | 2 of 3 |
| UNSW → UNSW | Tree baseline | 5.0% | 2 of 3 | 66.7% | 6.8% | 1.4% | 2 of 3 |
| UNSW → UNSW | Network | 4.9% | 2 of 3 | 66.1% | 6.0% | 2.3% | 2 of 3 |
| CIC → UNSW | Tree baseline | 87.8% | 0 of 3 | 100.0% | 100.0% | 0.1% | 0 of 3 |
| CIC → UNSW | Network | 88.0% | 0 of 3 | 92.9% | 84.9% | 8.9% | 0 of 3 |
| UNSW → CIC | Tree baseline | 93.8% | 0 of 3 | 65.6% | 98.8% | 33.2% | 0 of 3 |
| UNSW → CIC | Network | 94.8% | 0 of 3 | 56.7% | 59.6% | 30.8% | 0 of 3 |

Coverage and error columns describe what would happen if the policy were ignored where it refuses. Runs without any usable source limit count as zero coverage. A refusal on UNSW → UNSW because the limits could not be shown on source flows is a cautious outcome, not an error. The value of this method is the refusal: it detects that a model does not fit the new network without using target labels. It does not make the model work there.

## G4: sensor errors

These are errors of the measuring device, not of an attacker. Each cell shows the largest share of changed decisions, and in brackets the number of within-dataset runs that met both limits.

| Model | Time error 5% | 1% packets lost | 5% packets lost | Both |
|---|---|---|---|---|
| Logistic Regression | 0.3% (6 of 6) | 0.2% (6 of 6) | 0.8% (5 of 6) | 0.9% (5 of 6) |
| Decision Tree | 0.3% (6 of 6) | 1.0% (3 of 6) | 4.3% (0 of 6) | 4.5% (0 of 6) |
| Random Forest | 0.2% (6 of 6) | 0.7% (5 of 6) | 3.2% (1 of 6) | 3.3% (2 of 6) |
| XGBoost | 0.4% (6 of 6) | 0.2% (6 of 6) | 1.1% (3 of 6) | 1.1% (3 of 6) |
| LightGBM | 0.3% (6 of 6) | 0.2% (6 of 6) | 0.7% (3 of 6) | 1.0% (1 of 6) |
| LightGBM, defended | 0.2% (6 of 6) | 0.2% (6 of 6) | 1.0% (1 of 6) | 1.1% (0 of 6) |
| Network, plain | 0.1% (6 of 6) | 0.1% (6 of 6) | 0.7% (4 of 6) | 0.7% (5 of 6) |
| Network, full loss | 0.1% (6 of 6) | 0.1% (6 of 6) | 0.5% (6 of 6) | 0.6% (6 of 6) |

## G6: cost of explanations

Alerts and the riskiest flows get an explanation. Identical flows share one. Time includes risk scoring.

| Direction | Detector | Flows explained | Time saved | Lowest time saved | Wrong decisions explained | Passed |
|---|---|---|---|---|---|---|
| CIC → CIC | Tree baseline | 30.7% | 61.6% | 37.0% | 76.2% | 0 of 3 |
| CIC → CIC | Network | 32.2% | 34.0% | 29.4% | 86.6% | 0 of 3 |
| UNSW → UNSW | Tree baseline | 20.1% | 63.7% | 43.1% | 100.0% | 2 of 3 |
| UNSW → UNSW | Network | 20.1% | 52.2% | 46.7% | 100.0% | 1 of 3 |
| CIC → UNSW | Tree baseline | 36.9% | 51.5% | 38.6% | 70.8% | 0 of 3 |
| CIC → UNSW | Network | 66.2% | 23.4% | 8.1% | 93.8% | 0 of 3 |
| UNSW → CIC | Tree baseline | 95.7% | -5.3% | -21.1% | 100.0% | 0 of 3 |
| UNSW → CIC | Network | 94.1% | -11.7% | -17.4% | 99.9% | 0 of 3 |

Explanations of the selected flows are identical to those from explaining everything. Risk scoring needs five models and a neighbour search, so it uses up much of the saving for the fast network. Times were measured while other programs were running, and the last nine runs after a restart on a quieter computer, so small differences mean little. The share of explained flows does not depend on computer load.

## G7: leakage and provenance

Hashes of raw files, tables, partitions, models and results are in `results/xids/gaps/provenance.json`.

| Dataset | Seed | Model | Near copies in test | Macro-F1, all | Macro-F1, without near copies |
|---|---|---|---|---|---|
| CIC | 11 | LightGBM | 69.9% | 0.989 | 0.994 |
| CIC | 22 | LightGBM | 70.2% | 0.989 | 0.993 |
| CIC | 42 | LightGBM | 70.1% | 0.989 | 0.994 |
| UNSW | 11 | XGBoost | 91.5% | 0.900 | 0.888 |
| UNSW | 22 | Random Forest | 91.4% | 0.911 | 0.895 |
| UNSW | 42 | XGBoost | 91.5% | 0.912 | 0.904 |

Near copies have the same packets, bytes and protocol as a training flow and differ only in duration. They are not exact duplicates, but they make a random split easier than real use.

## Cost

| Model | Microseconds per flow | Size, KB |
|---|---|---|
| Logistic Regression | 1.0 | 2 |
| Decision Tree | 0.3 | 33 |
| Random Forest | 8.8 | 4215 |
| XGBoost | 6.1 | 657 |
| LightGBM | 20.5 | 677 |
| Network, plain | 7.4 | 47 |
| Network + robustness | 6.0 | 47 |
| Network, full loss | 7.6 | 47 |

Times are for batches of 40,000 flows on this computer while other jobs were running, so treat them as rough.

## Limits

1. Both datasets were used in this project before. The results are retrospective, not a blind test.
2. Each dataset comes from one lab. Two datasets cannot show that a method works on networks in general.
3. CIC-IDS2017 has known labelling errors, and its published flow file was used as it is.
4. About 350,000 CIC rows and 143,000 UNSW rows share all six measurements with a row of the other class. No model using only these features can separate them.
5. Neither dataset contains industrial traffic, so no industrial claim is supported.
6. Studies listed in [REMAINING_BLOCKERS.md](REMAINING_BLOCKERS.md) already cover cross-dataset failure and joint robust training. Novelty needs a full literature review.

## Reproduce

```powershell
python -m pip install -r requirements.txt
python scripts/run_xids.py build --dataset cic
python scripts/run_xids.py build --dataset unsw
python scripts/run_xids.py train --source cic --seed 11
python scripts/run_xids.py lock
python scripts/run_xids.py evaluate --seed 11
python scripts/run_xids_analysis.py adversarial --seed 11
python scripts/run_xids_analysis.py explain --seed 11
python scripts/run_xids_analysis.py drift --dataset cic
python scripts/run_xids_ablation.py --seed 11
python scripts/run_xids_gaps.py fit --source cic --seed 11
python scripts/run_xids_gaps.py lock
python scripts/run_xids_gaps.py evaluate --seed 11
python scripts/run_xids_gaps.py cost
python scripts/run_xids_gaps.py provenance
python scripts/summarize_xids.py
python scripts/report_xids.py
```

Repeat `train` and `fit` for both sources and all seeds before the matching `lock`, and the later stages for all seeds and both datasets. An existing lock is never overwritten.
