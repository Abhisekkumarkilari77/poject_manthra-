# Phase 2 result: label-efficient training

Run on 1 January 2027, after lock 2. Labels in time order, scored on the **selection part** of CIC and UNSW, three seeds. No report flow was scored.

**In short:** the rule picked **R2, the network without pretraining**. Pretraining and self-training gave no clear gain, and the network is not more label-efficient than the forest.

## The five recipes, 2,000 labels (macro-F1, mean of 3 seeds)

| Recipe | What it is | CIC | UNSW | CIC→UNSW | UNSW→CIC | Worst |
|---|---|---|---|---|---|---|
| R1 | forest | 0.709 | 0.858 | 0.864 | 0.941 | 0.709 |
| **R2** | **network, no pretraining** | 0.726 | 0.872 | 0.868 | 0.939 | **0.726** |
| R3 | pretrained network | 0.721 | 0.870 | 0.870 | 0.804 | 0.721 |
| R4 | R3 + self-training | 0.727 | 0.870 | 0.869 | 0.941 | 0.727 |
| R5 | mean of R1 and R4 | 0.714 | 0.861 | 0.864 | 0.942 | 0.714 |

R4 is 0.0004 above R2 on its worst setting. Within 0.005 the earlier recipe wins, so R2 is chosen.

The ranking says little about the models. The worst setting is CIC for every recipe, where all five catch the same attacks (see below) and differ mainly in false alarms.

## Fewer labels (mean over the four settings)

| Labels | R1 forest: recall / false alarms / macro-F1 | R2 network: recall / false alarms / macro-F1 |
|---|---|---|
| 500 | 0.642 / 0.014 / 0.756 | 0.584 / 0.012 / 0.747 |
| 1,000 | 0.831 / 0.025 / 0.850 | 0.758 / 0.019 / 0.838 |
| 2,000 | 0.836 / 0.032 / 0.843 | 0.813 / 0.024 / 0.852 |

At 500 and 1,000 labels the forest is ahead. At 2,000 the network is ahead by 0.009. The full table is `label_curve.csv`.

## Why CIC stops at 39% recall

The first day of CIC holds no attack. In seed 11 the labels have no attack for the first 6 batches and only 2 to 47 up to batch 9. A threshold needs a model trained on earlier labels of both kinds, so batches 0 to 9 of 16 have **no threshold and raise no alarm**. From batch 14 the chosen recipe catches all attacks. With 500 labels CIC never gets a threshold (recall 0).

The rule (no alarm rather than a guessed threshold) was fixed before the run and is not changed. It will also hold down every CIC result that depends on an alarm in phases 3 and 4 (G3, G5, G9).

## Across networks

| R2, 2,000 labels | Recall | False alarms |
|---|---|---|
| CIC→UNSW | 0.962 | 0.023 |
| UNSW→CIC | 0.937 | 0.030 |

All 6 cross-network runs of R1, R2, R4 and R5 reach recall 0.80 with false alarms of 0.05 or less. **This is not a G1 result:**

- the selection part was used to choose the recipe;
- the two G1 checks (near copies of labelled flows, and the rule that only remembers hosts) have not been run;
- the run uses up to 2,000 labels from the new network, and 2,000 rows from the other;
- the forest does as well, so this does not come from the new training.

## Cost

Mean training seconds per cross run, three runs at a time: forest 72 to 85, network 73 to 77, with self-training 629 to 640. The choice took 44 minutes and the label curve 12.
