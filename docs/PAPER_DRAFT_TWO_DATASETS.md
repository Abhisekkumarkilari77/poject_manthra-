# Cross-Dataset Generalization of Explanation-Aware Robust Network Intrusion Detection Under Concept Drift and Black-Box Adversarial Attacks

*Draft, 24 December 2026. Add authors, venue format and page limit. References marked "to verify" must be checked before submission.*

## Abstract

Machine-learning intrusion detectors often score highly on the dataset used to train them and poorly elsewhere. We study this problem on CIC-IDS2017 and UNSW-NB15 with 13 flow features that have the same definition in both datasets. We compare five baselines with a small neural network trained jointly for classification, generalization, robustness and explanation stability. Models, thresholds and the protocol were locked before the final evaluation. Within a dataset the best baselines reach a macro-F1 of 0.989 on CIC and 0.909 on UNSW. Training on CIC and testing on UNSW fails for all models. In the other direction the network outperforms tree ensembles but not consistently logistic regression. Joint training raises the share of attacks caught under strong constrained changes from 11.7% to 79.3% on CIC and from 13.9% to 26.1% on UNSW, and it makes SHAP explanations more stable. Retraining with 10% of past labels repairs a drift on CIC but gives little benefit on UNSW. A feasibility check refused automatic use in all cross-dataset runs without target labels, while a learned fusion of risk signals did not reliably beat a single signal. Robustness and stable explanations within a dataset therefore did not produce generalization across datasets.

## 1. Introduction

A detector is useful only if it works on a network it was not trained on. Earlier work warns that closed-dataset results say little about operational use [1], and cross-dataset studies report large losses [2], [3]. Detectors must also withstand attackers who change their traffic, follow changing traffic over time and give explanations an analyst can rely on. These properties are usually studied separately. We measure them together on the same models and data.

Our contributions are:

1. A shared feature contract for the two datasets, with matched byte units and an analysis of which features change direction.
2. A locked comparison of five baselines and a jointly trained network in four directions, including negative results.
3. An evaluation of constrained black-box changes, drift and explanation reliability for the same models, with an ablation of each loss term.
4. Tests, with pass marks fixed in advance, of risk fusion, abstention, sensor errors and explanation cost, including the ones that failed.

## 2. Related work

**Cross-dataset detection.** Cantone et al. found cross-dataset performance close to chance for most combinations [2]. Layeghy and Portmann studied generalization across NetFlow datasets [3]. We add matched units, robustness and explanation measurements on the same models.

**Adversarial examples.** Apruzzese et al. argue for realistic attacker limits in network intrusion detection [4]. We follow this by letting the sender only add or delay traffic.

**Concept drift.** ADWIN detects changes in a stream of errors [5]. Recent work reduces the labels needed for updates (to verify, arXiv 2412.16264).

**Explanations.** SHAP assigns a contribution to each feature [6]. Adebayo et al. show that explanations need sanity checks [7]. Explanation-guided adversarial training has been proposed for other data types (to verify, arXiv 2603.01938), so joint training as such is not claimed as new.

**Selective prediction.** Geifman and El-Yaniv reject uncertain inputs to control the error of the rest [11]. Such guarantees assume that test data resemble calibration data, which is why we add a check for unfamiliar flows.

**Evaluation practice.** Arp et al. list common errors such as leakage and unsuitable baselines [8]. Our split, locking and baseline choices address these.

## 3. Method

**Features.** Each flow is described by duration, forward and backward packets, forward and backward IP bytes, and whether it is UDP. Thirteen features are derived from these values. CIC payload bytes are converted to IP bytes.

**Baselines.** Logistic regression, decision tree, random forest, XGBoost and LightGBM, with two settings each selected on source validation data.

**Joint network.** A network with two hidden layers of 64 units minimizes

L = L_class + α L_gen + β L_rob + γ L_exp.

L_class is class-balanced cross-entropy. L_gen is the variance of the loss across three groups of source attack types and normal-traffic periods. L_rob is the cross-entropy on randomly changed but valid copies of each flow. L_exp is one minus the cosine similarity between the gradient-times-input explanations of a flow and its changed copy. We compare six on/off combinations.

**Selection.** The variant is chosen by the mean ROC-AUC on held-out attack types of the source dataset. Target data are never used.

**Attack model.** The attacker controls forward traffic only and may slow the flow, add packets or pad them, up to 1.5 or 5 times. We test transfer from a substitute model, decision-only access and score access with up to 200 queries.

**Drift.** Models are trained on CIC Monday to Wednesday or UNSW January, then tested on 12 later windows in time order. We compare no update, recalibration, retraining after each window and retraining on an alarm.

**Explanations.** We estimate SHAP values by permutation sampling with the same procedure for all models. We measure additivity, similarity under changes, effect of removing top features and similarity to a model trained on random labels.

**Risk and abstention.** Each decision gets three signals: closeness to the threshold, mean distance to the five nearest of 5,000 training flows, and disagreement with four or five other models. Non-negative fusion weights are learned on source attack families withheld from the models. The policy accepts the largest share of flows for which one-sided 95% bounds on source data keep misses under 10% and false alarms under 5%. It refuses automatic use if no such share of at least half the flows exists, or if more than 10% of unlabelled target flows are less familiar than 95% of source flows.

**Sensor errors.** Durations change by up to 5%, and 1% or 5% of packets are lost with their bytes. Limits are 2% changed decisions and a loss of 0.01 macro-F1.

**Explanation cost.** Only alerts and flows above the 80th percentile of source risk are explained. Identical flows share one explanation.

## 4. Data

CIC-IDS2017 [9] has 2,830,743 labelled flows and UNSW-NB15 [10] has 2,540,047. After keeping TCP and UDP and limiting identical flows to 20 copies, 2,114,796 and 1,653,775 remain. Identical flows never cross partitions. Each run uses 40,000 training, 20,000 validation and 40,000 test flows and is repeated with three seeds.

## 5. Results

### 5.1 Detection

Macro-F1 / attack recall / false positive rate, mean of three seeds.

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

![Macro-F1 by direction](../results/xids/figures/transfer.png)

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

### 5.2 Why transfer fails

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

Several features point toward attack in one dataset and toward normal in the other. A model that uses them confidently is confidently wrong after transfer. This may explain why tree ensembles, the best models within a dataset, are among the worst from UNSW to CIC.

### 5.3 Robustness

Share of attacks caught after constrained changes.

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

![Attacks caught before and after strong changes](../results/xids/figures/robustness.png)

### 5.4 Drift

| Dataset | Model | Earlier days | No update | Recalibrate | Retrain every window | Retrain on alarm |
|---|---|---|---|---|---|---|
| CIC | LightGBM | 0.993 | 0.856 | 0.850 | 0.941 | 0.938 |
| CIC | Network, full loss | 0.952 | 0.791 | 0.842 | 0.913 | 0.912 |
| UNSW | LightGBM | 0.911 | 0.890 | 0.888 | 0.892 | 0.898 |
| UNSW | Network, full loss | 0.807 | 0.815 | 0.826 | 0.828 | 0.827 |

![Errors over time, LightGBM](../results/xids/figures/drift.png)

### 5.5 Explanations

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

![Most important features](../results/xids/figures/importance.png)

### 5.6 Ablation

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

### 5.7 Risk fusion

Area under the risk-coverage curve. Lower is better.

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

### 5.8 Abstention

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

### 5.9 Sensor errors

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

### 5.10 Explanation cost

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

### 5.11 Near copies

| Dataset | Seed | Model | Near copies in test | Macro-F1, all | Macro-F1, without near copies |
|---|---|---|---|---|---|
| CIC | 11 | LightGBM | 69.9% | 0.989 | 0.994 |
| CIC | 22 | LightGBM | 70.2% | 0.989 | 0.993 |
| CIC | 42 | LightGBM | 70.1% | 0.989 | 0.994 |
| UNSW | 11 | XGBoost | 91.5% | 0.900 | 0.888 |
| UNSW | 22 | Random Forest | 91.4% | 0.911 | 0.895 |
| UNSW | 42 | XGBoost | 91.5% | 0.912 | 0.904 |

## 6. Discussion

The loss terms do what they are designed for. The robustness term improves robustness, and the explanation term improves explanation similarity. Neither makes detection from CIC to UNSW work, and the generalization term gives no clear gain. The three source groups come from one lab, so their differences may be too small to teach the model about another network.

Abstention gives the most useful result for deployment. It cannot repair a detector on a new network, but it signals that the detector should not decide alone there. Learned risk fusion was not reliable: a simple signal was better within each dataset, and equal weights beat the learned weights where fusion helped.

Stable explanations are also not proof of correct decisions. Explanations stayed similar under changes even where the detector missed almost every attack.

## 7. Limitations

Both datasets were used in our earlier experiments, so this is a retrospective study. Three seeds give limited statistical evidence. Each dataset comes from one lab. CIC-IDS2017 has known labelling errors. Attacks were simulated on flow records with random search. The ablation of robustness across all variants was added after the first results were seen. CIC drift is mostly the arrival of new attack types.

## 8. Conclusion

Joint training improved robustness and explanation stability within a dataset at a small cost in clean performance. Zero-shot generalization between CIC-IDS2017 and UNSW-NB15 remains unsolved. Future work should test on networks not used during development and use training data from several networks.

## References

1. R. Sommer and V. Paxson, "Outside the closed world: On using machine learning for network intrusion detection," IEEE Symposium on Security and Privacy, 2010, pp. 305–316.
2. M. Cantone, C. Marrocco and A. Bria, "On the cross-dataset generalization of machine learning for network intrusion detection," arXiv:2402.10974, 2024.
3. S. Layeghy and M. Portmann, "On generalisability of machine learning-based network intrusion detection systems," arXiv:2205.04112, 2022.
4. G. Apruzzese, L. Pajola and M. Conti, "The cross-evaluation of machine learning-based network intrusion detection systems," IEEE Transactions on Network and Service Management, vol. 19, no. 4, 2022, pp. 5152–5169. *(Supports cross-evaluation. The sentence on attacker limits needs a more specific source.)*
5. A. Bifet and R. Gavaldà, "Learning from time-changing data with adaptive windowing," SIAM International Conference on Data Mining, 2007. *(to verify)*
6. S. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," NeurIPS, 2017, pp. 4765–4774.
7. J. Adebayo et al., "Sanity checks for saliency maps," NeurIPS, 2018, pp. 9505–9515.
8. D. Arp et al., "Dos and don'ts of machine learning in computer security," USENIX Security, 2022, pp. 3971–3988.
9. I. Sharafaldin, A. H. Lashkari and A. A. Ghorbani, "Toward generating a new intrusion detection dataset and intrusion traffic characterization," ICISSP, 2018, pp. 108–116.
10. N. Moustafa and J. Slay, "UNSW-NB15: A comprehensive data set for network intrusion detection systems," MilCIS, 2015, pp. 1–6.
11. Y. Geifman and R. El-Yaniv, "Selective classification for deep neural networks," NeurIPS, 2017, pp. 4878–4887.
