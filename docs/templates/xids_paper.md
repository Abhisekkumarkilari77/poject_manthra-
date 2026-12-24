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

{{transfer}}

![Macro-F1 by direction](../results/xids/figures/transfer.png)

{{gains}}

### 5.2 Why transfer fails

{{features}}

Several features point toward attack in one dataset and toward normal in the other. A model that uses them confidently is confidently wrong after transfer. This may explain why tree ensembles, the best models within a dataset, are among the worst from UNSW to CIC.

### 5.3 Robustness

Share of attacks caught after constrained changes.

{{robustness}}

![Attacks caught before and after strong changes](../results/xids/figures/robustness.png)

### 5.4 Drift

{{drift}}

![Errors over time, LightGBM](../results/xids/figures/drift.png)

### 5.5 Explanations

{{explanation}}

![Most important features](../results/xids/figures/importance.png)

### 5.6 Ablation

{{ablation}}

### 5.7 Risk fusion

Area under the risk-coverage curve. Lower is better.

{{gap_fusion}}

### 5.8 Abstention

{{gap_abstention}}

### 5.9 Sensor errors

{{gap_measurement}}

### 5.10 Explanation cost

{{gap_cost}}

### 5.11 Near copies

{{gap_copies}}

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
