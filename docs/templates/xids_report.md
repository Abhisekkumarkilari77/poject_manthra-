# Final scientific report: two-dataset QACS-IDS

24 December 2026. Datasets: CIC-IDS2017 and UNSW-NB15. Seeds: 11, 22, 42. Every table is calculated by `scripts/report_xids.py` from `results/xids/summary`.

## Main answer

- **Training on CIC and testing on UNSW fails** for every model tested.
- **Training on UNSW and testing on CIC works partly.** The network beats the tree models, but plain logistic regression does about as well.
- **Robust training works within one dataset.** On CIC the network keeps most of its detections under strong changes. On UNSW it improves but stays weak.
- **Retraining repairs the drift on CIC.** UNSW shows little drift, and retraining gives almost no benefit there.
- **The joint loss makes explanations more stable**, at a small cost in clean accuracy.

{{objectives}}

"Complete" describes the software. "Evidence" describes what the experiments show. No pass mark was fixed in advance, so the evidence labels are a reading of the numbers made after seeing them.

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

## RG01: shared features

{{features}}

Attack AUC above 0.5 means larger values point toward attack. Where the two datasets sit on opposite sides of 0.5, a rule learned on one is wrong on the other. Values close to 0.5, such as forward mean size, carry little signal either way. Matching the units does not remove this problem, because the attacks themselves differ. CIC also has almost no UDP attacks (one after cleaning), while 4.4% of UNSW UDP flows are attacks.

{{without}}

Removing byte features hurts most within a dataset. No removal makes transfer from CIC to UNSW work.

## RG02: detection within and across datasets

Each cell is macro-F1 / attack recall / false positive rate, averaged over seeds.

{{transfer}}

A macro-F1 near 0.49 on UNSW means the model calls nearly everything normal.

ROC-AUC does not depend on the threshold:

{{auc}}

{{gains}}

The interval covers sampling of test flows, not variation between training runs. With three seeds, the seed-to-seed spread is the better guide. For UNSW to CIC it is large.

**Separate test with unlabelled target flows.** Here the network's feature scaling uses unlabelled flows from the target. This is adaptation, not zero-shot transfer. The result changes from seed to seed, so it is not a reliable fix.

{{target_aware}}

## RG03: robustness to black-box changes

Attackers may only slow a flow, add forward packets or pad them. Mild means up to 1.5 times and strong up to 5 times. Cells show the share of 300 attacks still caught.

{{robustness}}

Defended LightGBM catches the most attacks on CIC after strong changes. The full network does best on UNSW. The search is random, so a stronger search could evade more. These are edited flow records, not live network attacks.

## RG04: drift

Macro-F1 on 12 later windows. Updates use 10% of labels, from past windows only.

{{drift}}

On CIC the error jumps on Friday afternoon, when port scans and DDoS begin. PSI, ADWIN and the relation measure all react. Recalibration does not help because the model ranks the new attacks wrongly. Retraining does. Retraining only on an alarm works almost as well as retraining every window.

This drift is mainly new attack types and a higher attack share. The data cannot separate that from a true change in the meaning of the same traffic. "Earlier days" uses a random split of those days, so it is slightly optimistic.

## RG05: explanations

{{explanation}}

SHAP values add up to the model score exactly, and removing the top three features moves the score more than removing random ones. Small timing noise barely changes explanations. Strong valid changes do. Explanation strength is similar for right and wrong decisions, so a strong explanation is not evidence that a decision is right.

## RG06: joint loss, one part at a time

{{ablation}}

The robustness part drives the robustness gain, and the explanation part drives explanation similarity. The generalization part does not give a clear gain by itself. This table was added after the first results were seen. It changed no model and selected nothing.

## Cost

{{cost}}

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
python scripts/summarize_xids.py
python scripts/report_xids.py
```

Repeat `train` for both sources and all seeds before `lock`, and the later stages for all seeds and both datasets. An existing lock is never overwritten.
