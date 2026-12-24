# Final scientific report: two-dataset QACS-IDS

24 December 2026. Datasets: CIC-IDS2017 and UNSW-NB15. Seeds: 11, 22, 42. Every table is calculated by `scripts/report_xids.py` from `results/xids/summary`.

## Main answer

- **Training on CIC and testing on UNSW fails** for every model tested.
- **Training on UNSW and testing on CIC works partly.** The network beats the tree models, but plain logistic regression does about as well.
- **Robust training works within one dataset.** On CIC the network keeps most of its detections under strong changes. On UNSW it improves but stays weak.
- **Retraining repairs the drift on CIC.** UNSW shows little drift, and retraining gives almost no benefit there.
- **The joint loss makes explanations more stable**, at a small cost in clean accuracy.

{{gaps}}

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

{{features}}

Attack AUC above 0.5 means larger values point toward attack. Where the two datasets sit on opposite sides of 0.5, a rule learned on one is wrong on the other. Values close to 0.5, such as forward mean size, carry little signal either way. Matching the units does not remove this problem, because the attacks themselves differ. CIC also has almost no UDP attacks (one after cleaning), while 4.4% of UNSW UDP flows are attacks.

{{without}}

Removing byte features hurts most within a dataset. No removal makes transfer from CIC to UNSW work.

## G1: detection within and across datasets

Each cell is macro-F1 / attack recall / false positive rate, averaged over seeds.

{{transfer}}

A macro-F1 near 0.49 on UNSW means the model calls nearly everything normal.

ROC-AUC does not depend on the threshold:

{{auc}}

{{gains}}

The interval covers sampling of test flows, not variation between training runs. With three seeds, the seed-to-seed spread is the better guide. For UNSW to CIC it is large.

**Separate test with unlabelled target flows.** Here the network's feature scaling uses unlabelled flows from the target. This is adaptation, not zero-shot transfer. The result changes from seed to seed, so it is not a reliable fix.

{{target_aware}}

## G9: robustness to black-box changes

Attackers may only slow a flow, add forward packets or pad them. Mild means up to 1.5 times and strong up to 5 times. Cells show the share of 300 attacks still caught.

{{robustness}}

Defended LightGBM catches the most attacks on CIC after strong changes. The full network does best on UNSW. The search is random, so a stronger search could evade more. These are edited flow records, not live network attacks.

## G10: drift

Macro-F1 on 12 later windows. Updates use 10% of labels, from past windows only.

{{drift}}

On CIC the error jumps on Friday afternoon, when port scans and DDoS begin. PSI, ADWIN and the relation measure all react. Recalibration does not help because the model ranks the new attacks wrongly. Retraining does. Retraining only on an alarm works almost as well as retraining every window.

This drift is mainly new attack types and a higher attack share. The data cannot separate that from a true change in the meaning of the same traffic. "Earlier days" uses a random split of those days, so it is slightly optimistic.

## G5: explanations

{{explanation}}

SHAP values add up to the model score exactly, and removing the top three features moves the score more than removing random ones. Small timing noise barely changes explanations. Strong valid changes do. Explanation strength is similar for right and wrong decisions, so a strong explanation is not evidence that a decision is right.

## G11: joint loss, one part at a time

{{ablation}}

The robustness part drives the robustness gain, and the explanation part drives explanation similarity. The generalization part does not give a clear gain by itself. This table was added after the first results were seen. It changed no model and selected nothing.

## G2: risk fusion

The fused score combines uncertainty, novelty (distance to training flows) and disagreement between models. Its weights were learned on source attack families that the models had not seen. Values are the area under the risk-coverage curve, so lower is better.

{{gap_fusion}}

Fusion misses its pass mark. Within a dataset, uncertainty or disagreement alone is already very good, and novelty adds noise. From UNSW to CIC fusion beats the signal chosen on source, but equal weights do better still. The learned weights are therefore not the reason for the gain.

## G3: feasibility-aware abstention

The policy allows automatic decisions only if source flows show that misses stay under 10% and false alarms under 5%, and if at most 10% of unlabelled target flows look unfamiliar.

{{gap_abstention}}

Coverage and error columns describe what would happen if the policy were ignored where it refuses. Runs without any usable source limit count as zero coverage. A refusal on UNSW → UNSW because the limits could not be shown on source flows is a cautious outcome, not an error. The value of this method is the refusal: it detects that a model does not fit the new network without using target labels. It does not make the model work there.

## G4: sensor errors

These are errors of the measuring device, not of an attacker. Each cell shows the largest share of changed decisions, and in brackets the number of within-dataset runs that met both limits.

{{gap_measurement}}

## G6: cost of explanations

Alerts and the riskiest flows get an explanation. Identical flows share one. Time includes risk scoring.

{{gap_cost}}

Explanations of the selected flows are identical to those from explaining everything. Risk scoring needs five models and a neighbour search, so it uses up much of the saving for the fast network. Times were measured while other programs were running, and the last nine runs after a restart on a quieter computer, so small differences mean little. The share of explained flows does not depend on computer load.

## G7: leakage and provenance

Hashes of raw files, tables, partitions, models and results are in `results/xids/gaps/provenance.json`.

{{gap_copies}}

Near copies have the same packets, bytes and protocol as a training flow and differ only in duration. They are not exact duplicates, but they make a random split easier than real use.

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
python scripts/run_xids_gaps.py fit --source cic --seed 11
python scripts/run_xids_gaps.py lock
python scripts/run_xids_gaps.py evaluate --seed 11
python scripts/run_xids_gaps.py cost
python scripts/run_xids_gaps.py provenance
python scripts/summarize_xids.py
python scripts/report_xids.py
```

Repeat `train` and `fit` for both sources and all seeds before the matching `lock`, and the later stages for all seeds and both datasets. An existing lock is never overwritten.
