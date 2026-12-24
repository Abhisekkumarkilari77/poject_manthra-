# QACS-IDS project audit

## Existing implementation

| Component | Current implementation |
|---|---|
| Archive ingestion | `src/data/ingestion.py` streams selected CSV members from ZIPs without extracting them and supports stored ZIPs with data descriptors through `tar`/`bsdtar`. |
| Dataset/feature mapping | `configs/dataset_config.yaml` identifies CIC-IDS2017, UNSW-NB15, and ToN-IoT; `configs/feature_mapping.yaml` records pair-specific semantic feature eligibility. |
| Preprocessing and leakage controls | `src/data/preprocessing.py` fits transformations on source training data and keeps duplicate feature groups together; `src/utils/leakage.py` guards source-only tuning and calibration. |
| Models and calibration | `src/models/` provides tree and linear baselines, a compact MLP, probability calibration, and Random Forest tuning. |
| QACS-IDS decision system | `src/defense/` contains uncertainty, domain familiarity, constraint checks, risk fusion, and selective prediction. |
| Evaluation and robustness | `src/evaluation/`, `src/attacks/`, and `src/explainability/` implement metrics, ablations, attack simulations, and explanation diagnostics. |
| Experiment orchestration | `scripts/run_pair.py` prepares a source-only model; `scripts/run_all.py` runs configured directed transfers E1-E6. |

## Verified dataset state

The archive audit was run against the files already in `Data_sets/`; no archive
was extracted or downloaded.

| Dataset/archive | Result | Consequence |
|---|---|---|
| CIC-IDS2017 `MachineLearningCSV.zip` | Conventional ZIP; all member CRC checks passed. | Available for source/target experiments using verified mappings. |
| UNSW-NB15 `OneDrive_2026-11-21.zip` | Non-standard streaming ZIP; `tar -tf` listed all 739 entries and exited successfully. | The project can stream it with the existing fallback. The listing check is structural and is not reported as per-member ZIP CRC validation. |
| ToN-IoT raw `TON-IOT.zip` | Streaming listing failed: truncated input. | Raw archive remains blocked; never use partial contents. |
| ToN-IoT processed network `ToN-IoT-Processed-Network.zip` | Central directory passed; 23/23 selected network CSV members passed CRC checks; SHA-256 is recorded separately. | Approved for network-only cohorts in E2/E4/E5/E6, subject to the feature contract. |

The configured mapping permits flow duration and directional packet counts
under the processed-network feature contract. Byte counts and CIC protocol
remain excluded. E1-E6 execution is enabled, but complete six-direction
scientific evidence is not claimed until the frozen real-data runs and
validation gates have completed.

## Implemented audit safeguards

- `python -m src.data.validation_cli --all --archive-only` writes
  `results/dataset_audit/archive_integrity.json` and `.csv` without extracting
  or loading CSV data and computes streaming SHA-256 checksums by default.
- `--skip-sha256` omits checksums when a faster structural check is preferred.
- CSV quality scans default to a 200,000-row in-memory cap and record scanned
  and sampled row counts. A report labels its scope as a sample unless every
  scanned row was retained.
- Datasets whose archive audit is not valid are skipped rather than partially
  loaded; the command records the blocker and returns a failing exit status.

## Research limitations still open

This change establishes the required dataset-integrity gate; it does not claim
that the full research plan has been completed or that model accuracy improved.
The remaining work depends on usable data and controlled experiments:

1. Keep the processed-network archive's CRC, member, and SHA-256 provenance
   checks separate from the failed raw archive record.
2. Verify feature units and semantics for every participating dataset before
   expanding the common feature set.
3. Generate complete, reproducible six-direction and multi-seed results before
   retaining feature selection, resampling, domain adaptation, or ensemble
   changes.
4. Compare the QACS risk signals, selective gate, valid perturbation tests, and
   explanation reliability against matched baselines using source-only
   selection.

Do not treat synthetic smoke tests or the existing single-direction reports as
evidence that these open research questions have been resolved.
