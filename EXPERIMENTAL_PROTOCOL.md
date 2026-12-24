# Experimental protocol

The settings are in [configs/xids.yaml](configs/xids.yaml), written before any model of this study was trained. `results/xids/lock.json` holds the hash of that file, both flow tables, the label files and all models.

1. **Build** both datasets with the same cleaning. Labels are stored apart from features.
2. **Split** each dataset 60/20/20 by group of identical flows, separately for seeds 11, 22 and 42.
3. **Train** using source training flows. Choose settings, calibration and threshold using source validation flows.
4. **Choose the network variant** by source ROC-AUC on held-out attack types.
5. **Lock** all models.
6. **Evaluate** E01 CIC → CIC, E02 UNSW → UNSW, E03 CIC → UNSW and E04 UNSW → CIC.
7. **Test** robustness, drift and explanations with the locked models. Drift trains its own models because it needs a time split.

Zero-shot results and results that use unlabelled target flows are stored under different protocol names.

## Gaps G2, G3, G4, G6 and G7

These were added later the same day, when the research plan grew to eleven gaps. Their methods and pass marks are in [configs/xids_gaps.yaml](configs/xids_gaps.yaml), written before those experiments ran. Risk weights, limits and triggers were fitted on source flows and locked in `results/xids/gaps/lock.json` before evaluation. The abstention check uses unlabelled target flows. The transfer results of the same detectors on the same test flows were already known, so these are not blind tests. Each experiment was run once.

## Disclosures

- Both datasets were used earlier in this project. The study is retrospective.
- Building a dataset reads its labels to store them and count classes. Training for one source reads only that source's labels.
- No pass mark was fixed in advance for the first study (G1, G5, G8 to G11). The evidence labels in the report were written after seeing the results.
- The robustness test of all six loss variants was added after the first transfer results. It changed and selected nothing.
- No model, setting or threshold was changed after the lock.
- The search attack is random. It is a lower bound on what an attacker could do.
