# Phases 2 to 5: results

27 December 2026. Rules fixed before the run: `research/phase2_5/protocol.json`. Exploratory: only open development flows, all used in earlier studies. No final test label was used.

**No method meets its mark. No gap changes status.** 240 networks and 156 feature-set runs, both directions, six seeds.

## Phase 2: a new network (G1)

Mark: recall at least 80%, false alarms at most 5% and better than the plain network (with labels: also better than using the 500 target labels alone), in 12 of 12 runs.

| Method | No target labels: runs passed | 500 labels: runs passed | Macro-F1 change, no labels (CIC to UNSW / UNSW to CIC) | Macro-F1 change, 500 labels |
|---|---|---|---|---|
| Own scaling per network | 0 | 3 | +0.057 / -0.131 | +0.012 / +0.010 |
| CORAL | 0 | 1 | +0.010 / -0.193 | 0.000 / -0.006 |
| MMD | 0 | 2 | -0.010 / -0.192 | -0.002 / -0.003 |
| Domain-adversarial (DANN) | 0 | 1 | -0.135 / -0.148 | -0.011 / +0.004 |
| Adversarial training | 0 | 3 | +0.017 / -0.013 | +0.001 / 0.000 |

- Without target labels no run of any method meets the recall and false alarm limits. A weaker domain weight (0.1) does not change this.
- With 500 labels the labels do the work. The plain network reaches 0.749 and 0.902 macro-F1; the 500 labels alone reach 0.740 and 0.898.
- Scaling each network with its own unlabelled flows is the best of the eight with labels: above the plain network in 10 of 12 runs and above the labels alone in 11 of 12. The gains are small and not significant (p = 0.09 and 0.25), and it was picked after seeing the results, so it is a hypothesis only.
- A likely reason, not tested directly: matching the overall distributions cannot repair features whose direction is reversed. Eight of 13 are reversed between the two networks.

## Phase 3: stable features (G8)

Mark: clearly better than all 13 features in 12 of 12 runs. LightGBM, six features, no target label.

| Choice | Clearly better | Clearly worse | Mean macro-F1 gain |
|---|---|---|---|
| Jensen-Shannon, PSI (same sets) | 7 | 4 | +0.003 |
| Mutual information | 6 | 2 | +0.001 |
| Mutual information + Jensen-Shannon | 5 | 2 | +0.014 |
| Permutation importance | 5 | 2 | -0.003 |
| SHAP | 4 | 6 | -0.006 |
| Stability selection | 4 | 5 | +0.027 |
| Five random sets | 4 to 7 | 2 to 5 | +0.010 to +0.025 |

No choice is clearly better than picking six features at random. All 13 features score 0.491 and 0.414, close to useless on the new network, so small gains here mean little.

## Phase 4: finding wrong decisions (G5)

Not run again. Entropy, SHAP signals and a separate error estimator were already compared under shift in `results/xids/improve_v1/g5`: the explanation signals met all limits in 1 of 12 cases, entropy in 2 and the best extra model (a tree) in 4.

## Phase 5: one loss for everything (G11)

Mark for the full loss: at least +0.01 macro-F1 over plain in both directions, at most 0.01 lost on the source, and no less recall after attack. **Missed with and without labels.**

| 500 labels | Macro-F1 (CIC to UNSW / UNSW to CIC) | Recall after attack |
|---|---|---|
| Plain | 0.749 / 0.902 | 0.282 / 0.133 |
| Adversarial only | 0.750 / 0.902 | 0.329 / 0.508 |
| DANN only | 0.738 / 0.906 | 0.330 / 0.306 |
| DANN + adversarial | 0.731 / 0.900 | 0.334 / 0.542 |
| Full | 0.735 / 0.896 | 0.350 / 0.416 |

Adversarial training raises recall after attack without lowering macro-F1. The domain and calibration parts add no macro-F1. All arms had the same data, labels and epochs; adversarial arms take about three to five times longer to train.

## Phase 6

Not started. No candidate passed development, so there is nothing to confirm on a new dataset.

## Limits

- Fixed settings, one weight of 1 per loss and one weaker check. Other settings might do better, but searching for them on these reused flows would prove nothing.
- Six seeds of two datasets. The smallest possible p-value is 0.031, and p-values are not corrected for the number of comparisons.
- Results without near copies are in `summary_networks.csv` (`fresh_macro_f1`).
