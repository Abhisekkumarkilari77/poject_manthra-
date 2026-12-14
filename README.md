# Extended QACS-IDS

## Current Evidence Status

- **Gap 1 — Cross-benchmark generalisation:** Partial. Verified E1 and E3 evidence exists; E2, E4, E5, and E6 remain blocked by the truncated ToN-IoT archive.
- **Gap 2 — Three-signal risk engine:** Filled for E1 and E3 with real source-target evidence across seeds 11, 22, and 42.
- **Gap 3 — Selective prediction:** Filled for E1 and E3 with real source-target evidence across seeds 11, 22, and 42.
- **Gap 4 — Black-box robustness:** Filled for E1 and E3 across all 72 configurations (3 attack types x 4 budgets x 2 directions x 3 seeds, 200 flows/config, 100% valid perturbations).
- **Gap 5 — SHAP reliability:** Filled for E1 and E3 across all 24 condition-experiment-seed rows (`clean_source`, `cross_benchmark`, `small_noise`, `valid_adversarial`, >=100 matched pairs per row).
- **Gap 6 — Risk-triggered explanation.** The historical timing summaries reproduce. They lack the matched flagged-flow fidelity measurements needed to establish H6.
- **Gap 7 — Source isolation.** Historical four-way audits passed on E1/E3. New run provenance and calibration guards have fixture tests. Verification on fresh research runs remains pending.
- **Gap 8 — Feature semantic compatibility:** Filled. Feature mappings and compatibility checks are recorded.

All required E1/E3 evidence artifacts pass `python scripts/check_outputs.py`. Synthetic runs are smoke tests only and are rejected by `scripts/check_outputs.py`. A gap with real evidence pending must not be reported as filled.

### Gap 6 and Gap 7 verification for future runs

The gap runner resolves `configs/model_config.yaml` → `baselines.random_forest`
and checks the model parameters in `run.json` before fitting. The current
configuration uses 200 trees, depth 20 and minimum leaf size 2. Historical
gap-run records used 100 trees. Keep these model generations separate.
Four-way calibration accepts only `source_calibration`. Legacy callers must
explicitly pass `legacy=True` to calibrate on `source_val`.

New runs store evidence under
`results/runs/gap_evidence/<experiment>_s<seed>/<run_id>/`.
The `processed/` directory contains qualified split indices and a transformer
bound to the ordered source cohort. Unqualified historical `cic_s*_4way_*`
files remain in place and are excluded from resolution. Run-level CSVs live
in `tables/`. The `release/` directory preserves aggregate views at run time.
Schema 2 manifests store the configuration payload and paths relative to the
run directory. Rebuilding shared tables does not update sealed run digests.

The event policy explains inspected flows. The deployed risk policy explains
all inspections plus any accepted flows above the explanation threshold.
These sets can coincide. Timings record the seeded strategy order and actual
explanation success. H6 compares the same inspected IDs and deletion baseline
within each real E1/E3 seed. The prospective settings in `docs/hypotheses.yaml`
require at least 10% savings in both SHAP time and mean total latency for each
pair, full inspection capture, and an absolute flagged fidelity gap difference
of at most 1e-8. These are new decision criteria. Historical rows cannot
establish them.

### Real Gap 4–6 Evidence Run

The evidence runner accepts one or more supported experiment/seed pairs. It
resumes only completed attack checkpoints whose model, feature mapping, and
configuration hashes match:

```bash
python scripts/run_gap_evidence.py --experiments E1 E3 --seeds 11 22 42 --gaps 4 5 6
python scripts/make_tables.py
python scripts/check_outputs.py
```

Real attack evidence uses exactly 200 target attack flows for each attack type
and budget. SHAP conditions require at least 100 valid matched pairs. Runs that
cannot meet these requirements remain explicitly incomplete; synthetic output
is not accepted as real evidence. The UNSW archive integrity record indicates
a passed streaming listing and SHA-256 metadata, not a full CRC pass.
XAI timing records per-flow inference, risk, and explanation latency. Peak
memory is sampled process RSS during each SHAP call (`psutil`), not Python-heap
allocation alone.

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

# 7. Audit the existing archives before any real-data training (no extraction)
python -m src.data.validation_cli --all --archive-only
# 8. Run bounded quality scans only after archive verification passes
python -m src.data.validation_cli --all --max-rows 200000
# Use --skip-sha256 to skip the default streaming checksums for a faster audit.
python -m src.data.feature_mapping_cli --check
# Run the real-data matrix only after every required archive is verified
python scripts/run_all.py --stage all --seeds 5
python scripts/make_tables.py
python scripts/check_outputs.py
```

## Project Structure

- `configs/` — YAML configurations for datasets, semantic feature mapping, physical constraints, models, and experiments
- `docs/` — Gap matrix, literature matrix, pre-registered `hypotheses.yaml`, traceability, decisions log, and paper outline
- `src/` — Modular ML/DL implementation (`utils`, `data`, `models`, `defense`, `attacks`, `explainability`, `monitoring`, `evaluation`, `qacs.py`)
- `scripts/` — CLI runners (`run_pair.py`, `run_all.py`, `make_tables.py`, `check_outputs.py`)
- `notebooks/` — Interactive 32-section research notebook ([QACS_IDS_Colab_and_Jupyter.ipynb](notebooks/QACS_IDS_Colab_and_Jupyter.ipynb)) and beginner-friendly guide ([notebooks/README.md](notebooks/README.md))
- `tests/` — Unit, leakage, compatibility, end-to-end, and Phase 14 final-gate tests

The real-data paths and CSV member filters are configured in
`configs/dataset_config.yaml`. CSV bytes are streamed from the ZIP archives in
`Data_sets/`; no extracted dataset files are written. Archives using stored
entries with data descriptors are read through the system `tar`/`bsdtar`
command. Trained preprocessors and split indices are saved under
`results/processed/`.

The supplied `CIC-IDS2017.zip` lacks a `Protocol` column. The CIC-to-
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
By default, the deployment threshold maximizes source-validation Macro-F1
subject to a 5% source-validation FPR cap. The runner also supports
`--threshold-objective attack_recall`, which maximizes source-validation attack
recall under the same FPR cap. The latest seed-11 E1 run used the latter
objective; target labels were not used for selection. Per-target threshold
tables remain post-evaluation diagnostics only. See
`results/reports/results_driven_model_improvement.md` for controlled results.

Archive checks are saved under `results/dataset_audit/`. The quality-check CLI
keeps at most 200,000 rows per dataset in memory by default and records how many
rows were scanned versus sampled; use `--archive-only` to avoid reading CSVs.
The default audit computes streaming SHA-256 checksums; `--skip-sha256` omits
this full-file read when a faster structural check is preferred.

The current ToN-IoT ZIP fails the streaming archive listing as truncated: only
1,127 internal entries were listed before the reader reported missing data.
Do not treat ToN-IoT pair results as complete until the existing archive is
replaced with a complete copy; it does not need to be extracted. The UNSW
archive uses a streaming ZIP layout without a conventional central directory;
the pipeline reads it through `tar`/`bsdtar`, so its archive report distinguishes
a successful stream listing from ZIP CRC validation.

`E1-FE2` adds documented packet asymmetry, packet ratios, and log features to
the frozen E1 feature set, reuses the baseline Random Forest hyperparameters,
and still selects its threshold using CIC validation only. Its full UNSW test
metrics are written separately from the frozen baseline under `experiments/`
and `results/tables/`.

`E1-CW` compares `balanced` with `balanced_subsample` using CIC validation
only, selects the best Macro-F1 operating point under a 5% validation-FPR
limit, and evaluates only that frozen choice on the full UNSW test set.

## Cross-Dataset Accuracy History

These saved runs use different seeds, sampling, model settings, and threshold objectives. Only the paired E1 seed-11 threshold rows isolate threshold selection; do not interpret the other rows as controlled comparisons.

| Saved run | Direction / seed | Target rows | Accuracy | Macro-F1 | Attack recall | FPR | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| Original reduced E1 report | CIC → UNSW / earlier | 39,888 | 59.60% | 39.80% | 3.20% | n/a | Reduced test population; invalid for comparison with corrected full-test runs. |
| Corrected frozen E1 baseline | CIC → UNSW / 11 | 82,332 | 53.27% | 47.93% | 19.29% | 5.09% | Historical corrected full-test run. |
| E1-FE2 | CIC → UNSW / 11 | 82,332 | 53.30% | 47.96% | 19.33% | 5.09% | Derived features; negligible target change. |
| E1-CW | CIC → UNSW / 11 | 82,332 | 53.28% | 47.93% | 19.29% | 5.08% | `balanced_subsample` selected on CIC validation; no meaningful target gain. |
| Pairwise/grouped E1 | CIC → UNSW / 22 | 82,332 | 50.13% | 42.20% | 11.90% | 3.04% | Source-FPR-capped run. |
| Default RF source-cap E1 | CIC → UNSW / 22 | 82,332 | 50.24% | 42.07% | 11.53% | 2.34% | Separate saved configuration. |
| Unconstrained-threshold E1 | CIC → UNSW / 22 | 82,332 | 62.39% | 61.58% | 69.84% | 46.74% | High recall and accuracy with an unacceptable false-alarm rate. |
| Controlled E1, Macro-F1 threshold | CIC → UNSW / 11 | 82,332 | 50.06% | 42.17% | 11.91% | 3.19% | Paired comparator; threshold selected on CIC validation. |
| Controlled E1, attack-recall threshold | CIC → UNSW / 11 | 82,332 | 52.22% | 46.19% | 17.01% | 4.64% | Same source sample and model as comparator; source FPR cap 5%. |
| E3 source-cap run | UNSW → CIC / 11 | 200,000 | 66.04% | 44.79% | 10.14% | 20.24% | CIC target sample capped at 200,000 rows. |
| E3 saved run | UNSW → CIC / 22 | 200,000 | 65.32% | 44.94% | 11.36% | 21.41% | Different saved seed/configuration. |

The controlled E1 threshold change reduces false negatives from 39,935 to 37,619 and increases false positives from 1,179 to 1,716. It improves this one direction and seed's decision trade-off; ROC-AUC and PR-AUC are unchanged. It does not establish a general model improvement or reliable cross-dataset performance. The full diagnosis, confusion matrices, attack-category results, and limitations are in `results/reports/results_driven_model_improvement.md`.

### Latest E1 Run Record

- Seed: `11`; feature set: `legacy`; source: CIC-IDS2017; target: the full 82,332-row official UNSW-NB15 testing CSV.
- Features: `flow_duration_s`, `fwd_packets`, `bwd_packets`, `total_packets`, `packet_rate`, `fwd_bwd_pkt_ratio`.
- Threshold objective: maximize attack recall on CIC source validation subject to a 5% source FPR cap; selected threshold `0.36`.
- Target metrics: accuracy `52.22%`, Macro-F1 `46.19%`, attack recall `17.01%`, FPR `4.64%`.
- Saved evidence: `results/reports/controlled_model_comparison.csv`, `results/reports/classification_E1_s11.json`, `results/reports/attack_categories_E1_s11.csv`, and `results/predictions/E1_s11.csv`.

The previous 59.60% accuracy came from a reduced test population. Historical seed-11 results and the new controlled seed-11 rerun have different split/sampling artifacts, so compare only within the controlled threshold ablation when attributing changes to threshold selection. The full diagnosis, bidirectional results, category recall, and data limitations are in `results/reports/results_driven_model_improvement.md`.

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
