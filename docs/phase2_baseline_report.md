# Phase 2 — Baseline Reproduction

## Scope and outcome

This phase reproduced the two requested cross-dataset directions with seed 11, using only CIC-IDS2017 and UNSW-NB15:

- **E1:** train on CIC-IDS2017; test on the official UNSW-NB15 testing set.
- **E2:** train on the official UNSW-NB15 training set; test on CIC-IDS2017.

The existing feature mapping, preprocessing, Random Forest model family, calibration, source-validation threshold selection, and QACS-IDS decision pipeline were retained. No model optimization was performed. Dataset archives were read as archives; they were not extracted or modified.

Both experiments completed and their leakage audits passed. The measured transfer performance is weak, particularly for attack detection. These are baseline reproduction results, not accuracy improvements.

## Results

Confusion matrices use `[[TN, FP], [FN, TP]]`, with Attack as the positive class.

| Metric | E1: CIC-IDS2017 → UNSW-NB15 | E2: UNSW-NB15 → CIC-IDS2017 |
|---|---:|---:|
| Run ID | `20261126T051221890637Z` | `20261126T050313943120Z` |
| Source / target rows | 200,000 / 82,332 | 175,341 / 200,000 |
| Accuracy | 50.0632% | 66.0405% |
| Macro-F1 | 42.1658% | 44.7867% |
| Weighted-F1 | 40.0031% | 65.5381% |
| Attack precision | 82.0712% | 10.9537% |
| Attack recall / detection rate | 11.9055% | 10.1388% |
| False-positive rate | 3.1865% | 20.2352% |
| False-negative rate | 88.0945% | 89.8612% |
| Source-selected threshold | 0.49 | 0.89 |
| Confusion matrix | `[[35821, 1179], [39935, 5397]]` | `[[128084, 32493], [35426, 3997]]` |
| Training time | 75.687 s | 37.661 s |
| Inference time | 2.894 s | 12.229 s |
| Inference scope | Full `QACSIDS.decide()` on all target rows, one batch | Full `QACSIDS.decide()` on all target rows, one batch |

Inference time is the end-to-end batch measurement, including preprocessing, model/calibration, and QACS decision/risk checks; it is not a per-request service benchmark.

### Per-class metrics

| Experiment | Class | Precision | Recall | F1 |
|---|---|---:|---:|---:|
| E1 | Benign | 47.2847% | 96.8135% | 63.5372% |
| E1 | Attack | 82.0712% | 11.9055% | 20.7945% |
| E2 | Benign | 78.3340% | 79.7648% | 79.0430% |
| E2 | Attack | 10.9537% | 10.1388% | 10.5305% |

The low attack recall means E1 misses 39,935 of 45,332 target attacks and E2 misses 35,426 of 39,423 target attacks. Accuracy alone is misleading: always predicting Attack on E1's target would score 55.05%, and always predicting Benign on E2's target would score 80.29%, both above the corresponding model accuracy. Per-class and category-level error inputs are saved for follow-up analysis.

## Leakage controls and exact setup

- **Fixed seed:** 11.
- **Sampling:** existing seeded reservoir sampling, capped at 200,000 rows per dataset. E1 uses the 200,000-row CIC sample and all 82,332 rows of the official UNSW testing CSV. E2 uses all 175,341 rows of the official UNSW training CSV and a 200,000-row CIC sample.
- **Source split:** 80/20 source train/validation with identical harmonized feature rows kept in the same partition. E1 has 160,505 train and 39,495 validation rows; E2 has 141,188 train and 34,153 validation rows.
- **Features:** the existing legacy mapping produces `flow_duration_s`, `fwd_packets`, `bwd_packets`, `total_packets`, `packet_rate`, and `fwd_bwd_pkt_ratio`. Base features map from CIC `Flow Duration`, `Total Fwd Packets`, and `Total Backward Packets`, and from UNSW `dur`, `spkts`, and `dpkts`.
- **Preprocessing:** median imputation and `RobustScaler`, fitted only on source training data. The six selected model inputs are numeric, so no categorical features are used by these runs.
- **Model:** E1 uses the frozen E1 reference settings (400 trees, unlimited depth, minimum leaf size 5, balanced class weights, square-root feature sampling); E2 uses the existing settings (200 trees, depth 20, minimum leaf size 2, balanced class weights, square-root feature sampling).
- **Calibration and threshold:** isotonic calibration and threshold selection use source validation only; the objective is source-validation Macro-F1 under a 5% source-FPR cap. Target labels are used only for final evaluation and error analysis.
- **Feature selection:** none was fit on target data.
- **Audit:** both saved leakage audits contain eight events, no violations, and `passed: true`. They record source-only preprocessing/model fitting, source-validation calibration/risk/threshold steps, followed by final target evaluation.
- **Archive identity:** run configs record CIC `MachineLearningCSV.zip` at 235,102,953 bytes with SHA-256 `c3f26274b36c837ccf28ffd2dbf4582941c30b3ee70a635c6e5b2f87c4727928` (CRC passed), and the UNSW archive at 20,615,186,474 bytes with SHA-256 `70b273fc1f0d0ec2673c63d38d69b75213109f96795d5bb709136611c237e0b9` (stream listing passed). The baseline runner validates the archived inputs against the existing manifest and streams the configured CSV members without extracting the archives.

No preprocessing or feature-mapping changes were introduced for this reproduction. The recorded source split is duplicate-group-aware; its exact row counts differ from the older E1 `run_details.json` split of 160,000/40,000.

## Comparison with previous results

| Reference | Accuracy | Macro-F1 | Attack recall | FPR | Comparison |
|---|---:|---:|---:|---:|---|
| Previous controlled E1, CIC → UNSW, threshold 0.49 | 50.06% | 42.17% | 11.91% | 3.19% | Reproduced by the corrected E1 run to the reported precision, including the same confusion matrix. |
| Previous repository E3, UNSW → CIC | 66.04% | 44.79% | 10.14% | 20.24% | Reproduced as requested Phase 2 E2; results match to the reported precision. |
| Older saved E1 baseline in `experiments/E1_baseline_v2` | 53.27% | 47.93% | 19.29% | 5.09% | Not an apples-to-apples comparator: it used different sampling/split artifacts. The current E1 result is lower, but this difference does not establish a model regression. |

The repository names the reverse direction `E3` (CIC → ToN-IoT is repository `E2`). This report labels the requested UNSW → CIC direction **Phase 2 E2** and records `repository_experiment: E3` in its result/config files. ToN-IoT was not used for training or evaluation in this phase.

## Preserved initial E1 attempt

The combined E1/E2 invocation first produced an E1 run with the general defaults (200 trees, depth 20, minimum leaf size 2), rather than the frozen E1 reference settings. It is retained, not overwritten, under run ID `20261126T050313943120Z` (accuracy 52.2130%, Macro-F1 46.1797%, attack recall 17.0101%, FPR 4.6568%). It is not the E1 reproduction result in the main table. E1 was rerun with the frozen settings under run ID `20261126T051221890637Z`; both runs remain identifiable in the aggregate CSV and have separate configs, logs, confusion matrices, predictions, models, and leakage audits.

## Outputs

The following Phase 2 outputs were created or appended using unique run IDs:

- `results/phase2/baseline_results.csv` — aggregate metrics, timings, confusion counts, and artifact paths.
- `results/phase2/per_class_metrics.csv` and `results/phase2/attack_category_recall.csv` — per-class and attack-category metrics.
- `results/phase2/confusion_matrices/` — separate confusion matrices for each run.
- `results/phase2/experiment_configs/` — exact run configurations, dataset fingerprints, parameters, and output paths.
- `results/phase2/run_logs/` — run logs and leakage-audit JSONs.
- `results/phase2/predictions/` — target predictions for error analysis.
- `results/phase2/models/` — serialized models for each run.
- `scripts/run_phase2_baselines.py` — repeatable, append-only baseline runner.
- `tests/test_phase2_baselines.py` — focused output-preservation and archive-preflight tests.

Existing aggregate results were preserved; no prior result files were overwritten. The original dataset archives were not modified.

## Commands executed

```text
python -B scripts/run_phase2_baselines.py --experiments E1 E2 --seed 11
python -B scripts/run_phase2_baselines.py --experiments E1 --seed 11
python -B -m pytest tests/test_phase2_baselines.py -q
python -B -m pytest -q
```

The first baseline command generated the initial E1 attempt and E2. The second generated corrected E1 with the frozen E1 reference parameters. The run configurations save the Python executable, arguments, seed, git revision, package versions, hashes, and timings.

## Tests, warnings, and unresolved issues

- Focused Phase 2 tests: **2 passed**.
- Full suite after the Phase 2 changes: **37 passed, 1 skipped**.
- The test run emitted three `PendingDeprecationWarning`s from SHAP's colormap setup (`set_bad`, `set_over`, `set_under`); these did not fail tests and are unrelated to the baseline runner.
- Both experiments completed without a recorded experiment failure. Both leakage audits passed.
- Cross-dataset attack detection remains poor in both directions. Results are single-seed baselines and do not establish statistical significance or reliable performance across seeds.
- No optimization was started. No accuracy improvement is claimed.
