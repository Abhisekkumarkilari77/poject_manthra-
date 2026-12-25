# Recovery study: what was built and measured

**Exploratory.** Development flows only. The original status of every gap is unchanged, because no untouched data is left to confirm a result.

| Gap | Development target | Result on outer groups | What limits it |
| --- | --- | --- | --- |
| G1 | met | 12 of 12 runs with 500 flows labelled as they come. Recall at least 85.8%, false alarms at most 4.7%. | Without test flows that copy a labelled flow in all but duration, 6 of 12 runs pass; from CIC to UNSW false alarms rise to 6.1%. Source data adds little: macro-F1 0.871 against 0.870 for the labelled flows alone. |
| G10 | met | Within 0.002 macro-F1 of retraining on every window, with alarms in 22.0% (CIC) and 45.5% (UNSW) of windows. | Retraining on every second window does as well (0.001), so the detector shows no advantage over a schedule. The old detector also passes on these flows (0.008). Only 61.1% of useful retraining moments are caught (target 80%). |
| G2 | missed | Better than both comparators in 33 of 48 runs; 36 are needed. One detector wins only 9 of 24, and CIC to UNSW wins 6 of 12. | It wins 37 runs against the original comparator. The gap comes from LightGBM, whose uncertainty or a signal picked with the same labels is already as good. |
| G8 | met | Chosen features beat all 13 in 12 of 12 runs under the original rule. | Not a usable detector: recall is 9.4% from CIC to UNSW, and false alarms reach 56.1%. With the same 100 labels, training on all 13 features scores macro-F1 0.803 against 0.531, and there choosing features only hurts. |

## What was built

| Part | File |
|---|---|
| Rules, fixed before the runs | `configs/xids_recovery_v1.yaml` |
| Split of the open groups | `src/xids/recovery/partitions.py` |
| Alarm thresholds (G1) | `src/xids/recovery/calibration.py` |
| Few-label detectors (G1) | `src/xids/recovery/adaptation.py` |
| Retraining policies (G10) | `src/xids/recovery/drift_policy.py` |
| Risk scores (G2) | `src/xids/recovery/risk_fusion.py` |
| Feature choice and alignment (G8) | `src/xids/recovery/feature_alignment.py` |
| Runner, audit, reports | `scripts/run_xids_recovery.py`, `scripts/audit_xids_recovery.py`, `scripts/report_xids_recovery.py` |

## How it was tested

1. The open groups were split into adapt (50%), inner (20%) and outer (30%). No group is shared.
2. All 92 candidate settings were scored on inner groups with six seeds.
3. The written rules chose one setting per gap, and the choice was committed.
4. Only that choice and its comparators were scored on outer groups.

## Combined system

The new G1 detector was checked against limits of supported claims on the new network. The old claims cover other models and stay valid; these checks ask whether they carry over.

| Gap | Check | Direction | Value | Limit | Met |
| --- | --- | --- | --- | --- | --- |
| G4 | changed by sensor error | CIC → UNSW | 0.0243 | <= 2% | **no** |
| G4 | changed by sensor error | UNSW → CIC | 0.0129 | <= 2% | yes |
| G4 | macro-F1 drop | CIC → UNSW | 0.0459 | <= 0.01 | **no** |
| G4 | macro-F1 drop | UNSW → CIC | 0.0117 | <= 0.01 | **no** |
| G5 | wrong decisions flagged by entropy | CIC → UNSW | 0.9568 | >= 80% | yes |
| G5 | wrong decisions flagged by entropy | UNSW → CIC | 0.8397 | >= 80% | yes |
| G5 | correct decisions flagged by entropy | CIC → UNSW | 0.1699 | <= 20% | yes |
| G5 | correct decisions flagged by entropy | UNSW → CIC | 0.1505 | <= 20% | yes |
| G9 | attacks kept after valid changes, 50 queries | CIC → UNSW | 0.4228 | >= 70% | **no** |
| G9 | attacks kept after valid changes, 50 queries | UNSW → CIC | 0.8267 | >= 70% | yes |

**The new detector must not replace the existing ones.** It is sensitive to sensor errors, and on UNSW it is easy to fool.

## Not done

- The API and dashboard were not changed, because the new detector fails the checks above.
- G3, G6 and G7 were not rerun for the new detector. Their locked results are unchanged.
- Domain-adversarial training, Page-Hinkley, CUSUM, MMD and the mixture of experts were not built. They were not in the committed candidate list.
