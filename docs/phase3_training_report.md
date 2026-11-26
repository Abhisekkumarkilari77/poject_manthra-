# Phase 3 Initial Training Results

## Scope

This run trains unweighted, balanced, and balanced-subsample Random Forest candidates for the Phase 2 E1/E2 directions. The Phase 2 artifacts are unchanged. Preprocessing, calibration, and threshold selection use source training/validation only; target labels are used only for the final candidate evaluation.

Only CIC-IDS2017 and UNSW-NB15 were used. Archives were read without extraction or modification. CIC passed the recorded CRC check. The existing UNSW archive manifest records a successful stream listing and SHA-256, not a full CRC pass. ToN-IoT was not used because its existing integrity manifest records truncated input.

The verified feature mapping has three common primitive inputs (flow duration, forward packets, backward packets); the legacy model representation derives six model columns from them. The attached earlier class-weight comparison used the separate extended-feature E1 experiment and is not directly comparable.

## Source-validation candidate results

| Experiment | Candidate | Threshold | Macro-F1 | Attack recall | FPR | Selected |
|---|---|---:|---:|---:|---:|---|
| E1 | unweighted | 0.44 | 0.8938 | 0.8252 | 0.0406 | no |
| E1 | balanced | 0.49 | 0.8935 | 0.8472 | 0.0479 | no |
| E1 | balanced_subsample | 0.50 | 0.8939 | 0.8331 | 0.0430 | yes |
| E2 | unweighted | 0.89 | 0.8254 | 0.7789 | 0.0487 | no |
| E2 | balanced | 0.89 | 0.8274 | 0.7821 | 0.0491 | yes |
| E2 | balanced_subsample | 0.91 | 0.8255 | 0.7794 | 0.0493 | no |

## Frozen target-test results

| Experiment | Candidate | Accuracy | Macro-F1 | Attack recall | FPR | FNR | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| E1 | unweighted | 0.5006 | 0.4220 | 0.1197 | 0.0326 | 0.8803 | 0.7044 | 0.7346 |
| E1 | balanced | 0.5006 | 0.4217 | 0.1191 | 0.0319 | 0.8809 | 0.7022 | 0.7376 |
| E1 | balanced_subsample | 0.5006 | 0.4216 | 0.1189 | 0.0318 | 0.8811 | 0.7022 | 0.7393 |
| E2 | unweighted | 0.6653 | 0.4480 | 0.0961 | 0.1950 | 0.9039 | 0.4290 | 0.1661 |
| E2 | balanced | 0.6604 | 0.4479 | 0.1014 | 0.2024 | 0.8986 | 0.4496 | 0.1736 |
| E2 | balanced_subsample | 0.6584 | 0.4467 | 0.1012 | 0.2048 | 0.8988 | 0.4402 | 0.1693 |

Target outcomes are reported for evaluation only and did not select the model or threshold. Compare them with `metrics/*_phase2_comparison.csv`; no target metric alone is evidence of a reliable improvement.

## Reproducibility

- Seed: 11.
- Command: `scripts\run_phase3_initial_models.py --experiments E1 E2 --seed 11 --output-dir results\phase3\initial_training\resumed_20261126T1335Z`.
- The run configuration, model artifacts, source split manifests, target sample manifests, predictions, confusion matrices, and leakage audits are saved beside this report.
- Results are single-seed initial candidates. Multi-seed stability, resampling, hyperparameter search, calibration comparisons, feature ablations, and ToN-IoT training have not been performed.
