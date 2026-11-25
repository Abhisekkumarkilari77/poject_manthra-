# Extended QACS-IDS

**Quality-Aware Cross-Benchmark Selective Intrusion Detection System** (ML/DL Research Implementation — Phases 1–14).

This repository implements a strictly leakage-free, reproducible ML/DL pipeline for cross-benchmark network intrusion detection across **CIC-IDS2017**, **UNSW-NB15**, and **ToN-IoT (network subset)**, integrating:
1. **Cross-benchmark zero-shot evaluation** (E1–E6) plus controlled E1 ablations
2. **Three-signal risk engine**: Uncertainty `U(x)`, Domain Unfamiliarity `D(x)`, Feature Constraint Validity `V(x)`
3. **False-alarm-aware selective prediction** (Accept / Inspect)
4. **Query-limited black-box adversarial evaluation** (Transfer, Score-based, Label-only with perturbation validity auditing)
5. **SHAP reliability monitoring** (Fidelity, Stability, Consistency, Robustness)
6. **Risk-triggered lightweight explanations** (`R(x) > tau_e` or Inspect events)
7. **Leakage-free source-only calibration** (`DataSplit`, `FrozenPipeline`, automatic audit JSON)
8. **Semantic feature compatibility** (`configs/feature_mapping.yaml` + compatibility checks)

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Verify test suite (includes synthetic end-to-end smoke run)
pytest -q

# 3. Run synthetic end-to-end demo (no external multi-GB CSVs required)
python scripts/run_all.py --stage all --synthetic --seeds 3
python scripts/make_tables.py --synthetic

# 4. Recommended first real-data experiment: train on CIC, test on independent UNSW
python scripts/run_all.py --experiment E1 --stage cross_benchmark --seeds 1 --tune

# 5. Freeze E1, then run the controlled extended-feature experiment
python scripts/freeze_e1_baseline.py
python scripts/run_all.py --experiment E1-FE2 --stage cross_benchmark --seeds 1

# 6. Compare class weights on CIC validation, then evaluate the selected model on UNSW
python scripts/run_e1_class_weight_ablation.py

# 7. Run the full real-data experiment matrix stored as ZIPs in Data_sets/
python -m src.data.validation_cli --all
python -m src.data.feature_mapping_cli --check
python scripts/run_all.py --stage all --seeds 5
python scripts/make_tables.py
python scripts/check_outputs.py
```

## Project Structure

- `configs/` — YAML configurations for datasets, semantic feature mapping, physical constraints, models, and experiments
- `docs/` — Gap matrix, literature matrix, pre-registered `hypotheses.yaml`, traceability, decisions log, and paper outline
- `src/` — Modular ML/DL implementation (`utils`, `data`, `models`, `defense`, `attacks`, `explainability`, `monitoring`, `evaluation`, `qacs.py`)
- `scripts/` — CLI runners (`run_pair.py`, `run_all.py`, `make_tables.py`, `check_outputs.py`)
- `tests/` — Unit, leakage, compatibility, end-to-end, and Phase 14 final-gate tests

The real-data paths and CSV member filters are configured in
`configs/dataset_config.yaml`. CSV bytes are streamed from the ZIP archives in
`Data_sets/`; no extracted dataset files are written. Archives using stored
entries with data descriptors are read through the system `tar`/`bsdtar`
command. Trained preprocessors and split indices are saved under
`results/processed/`.

The supplied `MachineLearningCSV.zip` lacks a `Protocol` column. The CIC-to-
UNSW run therefore uses flow duration and directional packet counts; directional
byte features remain excluded until their measurement layer is verified for
these exact archives.

Cross-dataset feature sets are resolved separately for each directed pair.
Thus, CIC-IDS2017-to-UNSW-NB15 can use verified directional packet counts, while
pairs involving ToN-IoT currently use only flow duration until its packet-count
semantics are verified. Each pair gets its own fitted source model and saved
artifact; a model is never reused across incompatible feature spaces.

UNSW-NB15 source experiments use the archive's official training-set CSV, and
UNSW-NB15 target experiments use its official testing-set CSV. Source
train/validation/within-test splits keep identical harmonised feature rows
together to prevent exact duplicate leakage. Source shift augmentation is
disabled when it would mix those groups. Target labels remain evaluation-only.
The deployment threshold maximizes source-validation Macro-F1 subject to a
5% source-validation FPR cap. Per-target threshold tables are saved only as
post-evaluation diagnostics and never drive model or threshold selection.

The current ToN-IoT ZIP fails the system archive check as truncated: only 23
configured processed-network CSV members were listed before the read error.
Do not treat ToN-IoT pair results as complete until the existing archive is
replaced with a complete copy; it does not need to be extracted.

`E1-FE2` adds documented packet asymmetry, packet ratios, and log features to
the frozen E1 feature set, reuses the baseline Random Forest hyperparameters,
and still selects its threshold using CIC validation only. Its full UNSW test
metrics are written separately from the frozen baseline under `experiments/`
and `results/tables/`.

`E1-CW` compares `balanced` with `balanced_subsample` using CIC validation
only, selects the best Macro-F1 operating point under a 5% validation-FPR
limit, and evaluates only that frozen choice on the full UNSW test set.

## E1 Accuracy History

| Result | UNSW rows | Accuracy | Macro-F1 | Attack recall | Notes |
|---|---:|---:|---:|---:|---|
| Original E1 report | 39,888 | 59.6% | 39.8% | 3.2% | Earlier evaluation accidentally removed duplicate-feature rows; not comparable with the corrected full-test results. |
| Corrected E1 baseline | 82,332 | 53.27% | 47.93% | 19.29% | Preserved full UNSW test set. |
| E1-FE2 | 82,332 | 53.30% | 47.96% | 19.33% | Added derived features; change was negligible. |
| E1-CW | 82,332 | 53.28% | 47.93% | 19.29% | Selected `balanced_subsample` on CIC validation; no meaningful UNSW improvement. |
| Pairwise/grouped E1 run (seed 22) | 82,332 | 50.13% | 42.20% | 11.90% | Source FPR cap was 5%; target FPR was 3.04%. New split/seed differs from earlier runs, so this is not a controlled comparison. |

### Latest E1 Run Record

- Seed: `22`; feature set: `legacy`.
- Features: `flow_duration_s`, `fwd_packets`, `bwd_packets`,
  `total_packets`, `packet_rate`, `fwd_bwd_pkt_ratio`.
- Source members: `MachineLearningCVE/*.csv` from CIC-IDS2017.
- Target member: `*UNSW_NB15_testing-set.csv`; all 82,332 rows were evaluated.
- Threshold selection: source-validation Macro-F1 with a 5% source FPR cap.
- Saved files: [run metrics](results/runs/E1_s22_summary.json),
  [run configuration](results/runs/E1_s22_meta.json), and
  [target threshold diagnostics](results/tables/target_threshold_diagnostics_E1_s22.csv).

The original 59.6% accuracy was measured on a different, incorrectly reduced
test population. It should not be presented as an improvement or compared
directly with the corrected results. The corrected baseline and feature
ablation are recorded in [the E1 feature comparison](results/tables/feature_ablation.csv).

## Next Accuracy-Improvement Steps

The derived-feature and class-weight experiments produced almost no change in
UNSW attack recall. Treat cross-dataset shift as the next issue to investigate;
do not use UNSW test labels to choose features, models, or thresholds.

1. **Compare CIC sampling strategies.** Keep the current 200,000-row sample as
   the baseline. Compare it with stratified samples by archive member and
   attack category. Keep the CIC validation split policy fixed and report
   attack-category representation for each sample.
2. **Verify more common measurements.** Check byte counts, protocol, and any
   additional candidate features against both archive schemas and dataset
   definitions. Add only features with matching measurement meaning and units.
3. **Compare models on CIC validation.** Test the current Random Forest against
   Extra Trees and HistGradientBoosting using the same sample, features, and
   split. Choose candidates by Macro-F1 subject to a predeclared validation FPR
   limit of 5%.
4. **Freeze before target evaluation.** Select the model and threshold using
   CIC data only, then evaluate the frozen choice on all UNSW test rows. Report
   attack recall, precision, Macro-F1, FPR, and confusion matrix; do not retune
   from the UNSW result.
5. **Repeat the selected procedure across five seeds.** Report mean and
   standard deviation so improvements are not attributed to one random sample
   or split.
6. **Keep adaptation separate.** If zero-shot performance remains low, test
   unsupervised adaptation with unlabeled UNSW features as a separately named
   experiment. Keep UNSW labels test-only and do not combine adapted and
   zero-shot results.
