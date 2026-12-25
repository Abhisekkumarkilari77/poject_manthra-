# Failure and root cause analysis

16 of 32 criteria failed: 15 for G5 and 1 for G11. All G9 criteria passed.

| Gap | Criterion | Expected | Measured | Measured minus limit | Seeds meeting it |
| --- | --- | --- | --- | --- | --- |
| G5 | E01 lightgbm: wrong decisions flagged | >= 0.80 | 0.391 | -0.409 | 0 of 6 |
| G5 | E01 lightgbm: error-detection AUROC | >= 0.80 | 0.749 | -0.051 | 1 of 6 |
| G5 | E01 net_full: wrong decisions flagged | >= 0.80 | 0.290 | -0.510 | 0 of 6 |
| G5 | E01 net_full: error-detection AUROC | >= 0.80 | 0.518 | -0.282 | 0 of 6 |
| G5 | E02 net_full: wrong decisions flagged | >= 0.80 | 0.308 | -0.492 | 0 of 6 |
| G5 | E02 net_full: error-detection AUROC | >= 0.80 | 0.723 | -0.077 | 2 of 6 |
| G5 | E03 lightgbm: wrong decisions flagged | >= 0.80 | 0.056 | -0.744 | 0 of 6 |
| G5 | E03 lightgbm: error-detection AUROC | >= 0.80 | 0.386 | -0.414 | 0 of 6 |
| G5 | E03 net_full: wrong decisions flagged | >= 0.80 | 0.600 | -0.200 | 4 of 6 |
| G5 | E03 net_full: correct decisions flagged | <= 0.20 | 0.244 | +0.044 | 3 of 6 |
| G5 | E03 net_full: error-detection AUROC | >= 0.80 | 0.727 | -0.073 | 1 of 6 |
| G5 | E04 lightgbm: correct decisions flagged | <= 0.20 | 0.736 | +0.536 | 0 of 6 |
| G5 | E04 net_full: wrong decisions flagged | >= 0.80 | 0.231 | -0.569 | 0 of 6 |
| G5 | E04 net_full: correct decisions flagged | <= 0.20 | 0.337 | +0.137 | 0 of 6 |
| G5 | E04 net_full: error-detection AUROC | >= 0.80 | 0.335 | -0.465 | 0 of 6 |
| G11 | E04 within_long: macro-F1 gain over net_base | >= 0.01 | -0.129 | -0.139 | 0 of 6 |

## G5: explanation strength does not detect wrong decisions

**Root cause.** Strength is the sum of absolute SHAP values. It measures how hard the features push in total, not how close the decision is. A wrong decision can be as strongly explained as a correct one.

**Evidence**

- The useful direction is not stable. On development data wrong decisions had lower strength for the network trained on CIC and higher strength in the other three cases, so no single rule exists.
- Strength is only loosely related to uncertainty. Its rank correlation with entropy ranges from -0.57 to 0.77.
- On the same flows, entropy separates wrong decisions with an AUROC of 0.979 and 0.954 on CIC and 0.988 and 0.975 on UNSW. The errors are therefore detectable, but not by this signal.
- Across datasets the scale of strength moves. A threshold set for 18% false flags gives 73.6% for LightGBM from UNSW to CIC and 4.0% from CIC to UNSW.

| Direction | Detector | strength | conflict | attribution entropy | entropy | confidence | margin | novelty | disagreement |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CIC → CIC | LightGBM | 0.749 | 0.463 | 0.843 | 0.979 | 0.979 | 0.979 | 0.571 | 0.931 |
| CIC → CIC | Network | 0.518 | 0.563 | 0.678 | 0.954 | 0.954 | 0.951 | 0.583 | 0.980 |
| UNSW → UNSW | LightGBM | 0.962 | 0.944 | 0.442 | 0.988 | 0.988 | 0.988 | 0.897 | 0.955 |
| UNSW → UNSW | Network | 0.723 | 0.756 | 0.523 | 0.975 | 0.975 | 0.974 | 0.917 | 0.980 |
| CIC → UNSW | LightGBM | 0.386 | 0.512 | 0.548 | 0.692 | 0.692 | 0.692 | 0.577 | 0.781 |
| CIC → UNSW | Network | 0.727 | 0.167 | 0.408 | 0.846 | 0.846 | 0.823 | 0.440 | 0.866 |
| UNSW → CIC | LightGBM | 0.838 | 0.826 | 0.466 | 0.783 | 0.783 | 0.688 | 0.614 | 0.750 |
| UNSW → CIC | Network | 0.335 | 0.776 | 0.430 | 0.852 | 0.852 | 0.817 | 0.638 | 0.688 |

AUROC, mean of six seeds. All directions of the signals were fixed on development data.

**Proposed solution.** Use entropy or model disagreement to flag wrong decisions, and keep SHAP for showing why. Entropy meets all three limits for both detectors within each dataset, and in no cross-dataset case. This replaces the claim of G5; it does not fill it.

**Code change.** Set the flag signal to `entropy` in the G5 rule of `run_xids_final.py`. The signal is already calculated and frozen there.

**Scientific risk.** Entropy was one of seven comparison signals and its result has been seen. A claim about it needs a new test. At the natural error rate most flags are still false alarms, because errors are rare.

**Retesting.** Declare entropy as the only signal, keep the same limits, and test on a network not used in this project.

## G11: the loss weights do not help in both directions

**Root cause.** Two effects are mixed. First, the selected setting owes most of its gain to longer training, not to the loss. Second, longer training fits the source dataset more closely, and 8 of 13 features point toward attack in one dataset and toward normal in the other. A closer fit to UNSW therefore hurts on CIC.

**Evidence**

- The plain network trained for 30 epochs also loses 0.090 from UNSW to CIC, without any extra loss.
- Against that control, the selected setting changes macro-F1 by -0.001 on CIC and -0.005 on UNSW, so the loss itself brings no gain within a dataset. From CIC to UNSW it adds +0.080, clearly better in 5 of 6 runs.
- Source validation could not show the problem. The selected setting had the best source held-out AUC on UNSW (0.985) and the worst result of all settings on CIC.
- The generalization gradient has little to add. It is the smallest gradient, and its mean cosine with the class gradient is -0.06 on CIC and +0.31 on UNSW. It points against the class gradient in 58.3% and 25.0% of the epochs sampled.
- No tested setting meets all four limits:

| Loss setting | CIC → CIC | UNSW → UNSW | CIC → UNSW | UNSW → CIC |
| --- | --- | --- | --- | --- |
| Fixed weights 1/1/1/0.2 | -0.010 | -0.028 | +0.005 | +0.007 |
| Class loss x4 | -0.003 | -0.011 | +0.010 | -0.027 |
| Generalization loss x4 | -0.011 | -0.032 | +0.003 | +0.002 |
| Adaptive (uncertainty) weights | -0.003 | -0.005 | +0.040 | -0.037 |
| Gradient-norm balancing | -0.012 | -0.030 | +0.005 | +0.006 |
| Network, class loss x4, 30 epochs (selected for G11) | +0.011 | +0.024 | +0.151 | -0.129 |
| Without generalization loss | -0.009 | -0.023 | +0.006 | +0.022 |
| Without robustness loss | -0.001 | -0.006 | -0.001 | -0.005 |
| Without explanation loss | -0.009 | -0.022 | +0.016 | +0.009 |
| Network, plain, 30 epochs | +0.011 | +0.029 | +0.071 | -0.090 |

Macro-F1 difference from the plain 12-epoch network, mean of six seeds. Settings other than the selected one are shown for diagnosis only.

**Proposed solution.** Train on several networks, so that the generalization loss compares real networks and not three parts of one. Where that is not possible, use fewer epochs and features whose direction is known from protocol behaviour.

**Code change.** `data.folds` would return the network as the environment. `TunedNet` needs no change.

**Scientific risk.** Choosing epochs or features from the results above would use target labels.

**Retesting.** Both datasets have now been opened for this question. A new claim needs a dataset that this project has never used. For that reason no revised model was trained after the final test.

## G9: passed, with limits

- The training attack and the test attack are the same kind of search. A denser grid attack, written after the test, gives similar results: 88.6% on CIC and 79.7% on UNSW. The lowest single run is 69.7% on UNSW, just below the 70% limit.
- Robustness does not transfer. From CIC to UNSW only 6.9% of attacks are caught after the attack.
- A much simpler model does at least as well. LightGBM with monotone limits on six raw quantities keeps 94.1% and 85.6%, with a higher macro-F1 (0.968 and 0.883). It is less stable to sensor errors: 2.9% of its decisions change, against 0.4%.

## Gaps not retested in this study

| Gap | Why it is not verified | What would be needed |
|---|---|---|
| G1 | The two networks differ in feature direction, and 100 labels do not fix every run | Training data from more networks |
| G2 | A single signal, usually uncertainty or disagreement, is already strong within a dataset, and learned weights add noise | Drop the learned fusion and use one signal |
| G6 | On a new network most flows exceed the source risk threshold, so most get explained | A fixed budget of explanations instead of a threshold |
| G8 | Feature choice used labels of both datasets | Choose features before seeing target labels, then test on a new dataset |
| G10 | The mark was written after the results | Done in the completion study: the mark was missed on UNSW |

## Why four revised claims were missed

| Gap | Result | Likely cause (not tested separately) |
|---|---|---|
| G1 | Recall is at least 96.4% in every run. 11 of 12 runs meet the false alarm limit; the highest is 5.11%. | The threshold comes from about 250 labelled normal flows, so the real false alarm rate varies around its 4% target. |
| G2 | Clearly better in 30 of 48 runs, 62.5% for each detector. Within a dataset 20 of 24 are better and 0 worse. | The score is learned from errors on the source. From CIC to UNSW the errors are missed attacks that look certain, which the source never showed. |
| G8 | Clearly better in 9 of 12 runs: 6 of 6 from UNSW to CIC, 3 of 6 from CIC to UNSW. | The chosen features do not help where the source model finds almost no attacks. |
| G10 | Three of four cases meet it. UNSW with the network misses by a gap of 0.020: no alarm was raised, but retraining would have helped. | The alarm watches inputs and the error rate. Here the gain from retraining came without a change large enough to raise it. |

No claim was tuned and tested again. A lower false alarm target for G1 is the obvious change, but it would need new test data.
