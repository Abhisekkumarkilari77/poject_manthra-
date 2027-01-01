# Extended QACS-IDS

## Current study: two datasets, 25 December 2026

The project is a completed study on CIC-IDS2017 and UNSW-NB15. It tests eleven research gaps, listed in [RESEARCH_GAPS.md](RESEARCH_GAPS.md). All claims are limited to these two datasets.

| Scientific status | Gaps |
|---|---|
| Verified | G3 abstention, G4 sensor errors, G7 leakage prevention, G9 robustness |
| Partially verified | G6 explanation cost, G8 feature compatibility, G10 drift |
| Unsupported | G1 cross-dataset detection, G2 risk fusion, G5 explanation reliability, G11 joint loss |

**As first defined: 4 filled, 3 partly filled, 4 not filled.**
**By claim scope: 9 of 11 addressed** (4 as first defined, 4 narrower, 1 weak pass). G1 and G8 are open. The narrower claims were chosen after earlier results were known. See [status by scope](RESEARCH_GAPS.md#status-by-scope).

**Main result:** adversarial training keeps 88.4% (CIC) and 80.6% (UNSW) of attacks detected after the strongest tested attack, within each dataset. Detection from CIC to UNSW is too weak to use for every model without labels from the new network.

**Completion study:** seven revised claims were fixed first and tested once on flows that the final study had not scored. Three are met: G5 (entropy flags wrong decisions within a dataset), G6 (fewer explanations within a dataset) and G11 (a joint loss with 500 labelled flows of the new network). G1, G2, G8 and G10 are not met. The revised claims do not replace the original results above.

**Recovery study (exploratory):** new methods for G1, G2, G8 and G10, tested on development flows only. It changes no status. See its [report](results/xids/recovery_v1/reports/FINAL_IMPLEMENTATION_REPORT.md).

**Read:** [final report](FINAL_RESEARCH_REPORT.md), [paper](docs/PAPER_IEEE_PROVISIONAL.pdf), [why G5 and G11 failed](FINAL_ROOT_CAUSE_ANALYSIS.md), [audit](FINAL_SCIENTIFIC_AUDIT.md), [how to reproduce](FINAL_REPRODUCIBILITY_REPORT.md), [architecture](ARCHITECTURE.md). The [first two-dataset report](FINAL_SCIENTIFIC_REPORT.md) is kept as history.

Run the tests and the dashboard:

```powershell
python -m pytest -q tests/xids
```

```powershell
python -m src.xids.api
```

Then open http://localhost:8017. Everything below describes earlier studies and is kept as history.

## Scientific review of Gaps 1–8, 22 December 2026

**All eight gaps remain open at full uniform PCAP scope.** See the [v9 report](results/final_gap_resolution_v9/FINAL_SCIENTIFIC_REPORT.md), [completion matrix](results/final_gap_resolution_v9/FINAL_GAP_COMPLETION_MATRIX.csv), [test results](results/final_gap_resolution_v9/TEST_REPORT.json) and [output notebook](notebooks/OUTPUT.ipynb). Earlier release summaries below retain their original scope.

**Update, 24 December 2026:** on the 18 frozen CSV models Gap 6 now passes and Gap 4 is partial. See the [Gap 4 and 6 results](results/phase_4_6/REPORT.md). The sentence above concerns the uniform PCAP scope and still holds.

Five CIC capture hashes matched. The annotation replay reproduced 2,086,291 of 2,221,016 extracted rows and excluded 134,725. Eight complete UNSW captures survived the truncated archive. Exact temporal matching produced 115,958 candidate labels across 315,244 flows. ToN-IoT network captures remain missing. The uniform six-direction experiment is blocked. Historical CSV, CIC development and Track B results are reported separately.

The [within-UNSW trial](results/final_gap_resolution_v9/unsw_classifier.csv) trained on captures 1 and 10–12, calibrated on 13, froze policies on 14 and evaluated on 15–16. All six distinct seed and capture combinations met the numerical classifier limits. Both source caps selected identical thresholds. The [selective policies](results/final_gap_resolution_v9/unsw_selective.csv) missed the joint constraints. These same-day samples cannot establish cross-benchmark generalization.

### Reproduce the v9 review

Use Python 3.11 in a dedicated environment. Run from the repository root with the original archives in `Data_sets`, the existing CIC extraction and label caches in `results/uniform_resolution`, and the historical result directories intact. The historical replay reads `results/foundation/optimized`, `results/tables/remaining_gaps`, `results/v4/reassessment/cache`, `results/proposed_gaps`, `results/root_cause_fix/gap5` and `results/track_b_v3`.

```powershell
python -m pip install -r requirements.txt nfstream==6.6.0 nbformat
python scripts/run_final_gap_resolution_v9.py --resume
```

Omit `--resume` for a fresh integrity and CIC mapping pass. Use `--report-only` to regenerate the report and notebook from completed results. NFStream requires multiprocessing support. Scratch space must accommodate one uncompressed capture plus at least 2 GB free. Raw archives are read in place. The runner does not download datasets. It preserves earlier notebook cells, stores a pre-v9 notebook copy and writes generated tables under `results/final_gap_resolution_v9/`. Review the [blockers](results/final_gap_resolution_v9/REMAINING_BLOCKERS.md) before using candidate labels.

Run `python -m pytest -q tests` for current project tests. The master also runs archived project suites in isolated interpreters and returns a nonzero exit when they fail. The [test log](results/final_gap_resolution_v9/pytest.log) includes the historical snapshot, statistical and notebook failures. Third-party tests bundled in the archived vendor directory are excluded.

## V6 Complete Three-Benchmark Validation · 15 December 2026

[V6 Scientific Report](results/v6/docs/V6_SCIENTIFIC_REPORT.md) · [Final Gap Status](results/v6/docs/FINAL_GAP_STATUS.md) · [Final Limitations](results/v6/docs/FINAL_LIMITATIONS.md) · [IEEE Summary](results/v6/docs/IEEE_RESULTS_SUMMARY.md) · [Completion Matrix](results/v6/FINAL_COMPLETION_MATRIX.csv)

- **Gap 4 (All 6 Directions, `results/v6/gap4/`):** Completed `216` configurations (`43,200` rows, `0` arithmetic/budget errors). At `budget = 250`, risk inspection blocks `74.5%` (`E1` transfer) and `86.5%` (`E3` transfer), while `E2, E4, E5, E6` show `0.0%` inspection blocking.
- **Gap 5 (All 6 Directions, `results/v6/gap5/`):** Completed `72` cells (`54,000` paired SHAP comparisons). Across all `6` directions, `valid_adversarial` and `cross_benchmark` drop SHAP cosine similarity by `-0.4275` (`0.9883 -> 0.5608`) and `-0.3248` (`0.9883 -> 0.6635`), both `p_raw = 0.015625` (`p_holm = 0.109375` on `n = 6` directions).
- **Gap 6 & 3-Signal Ablation (`results/v6/gap6/`, `results/v6/ablation/`):** Audited `90` strategy rows (`18` runs × `5` strategies including `no_explanation`; `risk_triggered_frozen` saves `82.18%` SHAP time with `0.0` fidelity diff) and `810` ablation rows across `9` methods (`U, D, V, UV, DV, UD, A7, margin, marginD`).
- **3-Benchmark LODO (`results/v6/lodo/`):** Evaluated `9` LODO runs (`UNSW+ToN→CIC`, `CIC+ToN→UNSW`, `CIC+UNSW→ToN` × `11, 22, 42`); `LODO_CIC` raises attack recall to `57.26%` (at `47.86%` FPR), while `LODO_UNSW` (`0.17%` recall) and `LODO_TON` (`2.68%` recall) remain domain-shift limited.
- **Prospective External Validation:** Remains `pending` (`independent_sites = 0`, `confirmation_lock.json`) — only `CIC-IDS2017`, `UNSW-NB15`, and `ToN-IoT` are available.

## V5 retrospective validation & V4 boundaries · 15 December 2026

[V5 Scientific Report](results/v5/publication/V5_SCIENTIFIC_REPORT.md) · [Confirmation Lock (`pending`)](results/v5/manifests/confirmation_lock.json) · [V4 Boundaries Report](results/v4/boundaries/BOUNDARIES_REPORT.md)

- **V5 Phases 1–5 & retrospective Phase 7 (`results/v5/`):** Permanently guarded `fit_policy(hard=..., correct=...)` (`54/54` historical masks `identical = True`), verified `F6` and `F11` across all 3 datasets, evaluated `90` classifier runs (`R0`–`R4`), and showed `protect0.5` (`λ = 0.50` at `80%` coverage on `R0`) preserves `12.21%` automatic attack recall while lowering accepted error to `56.46%` (vs. `57.35%` for corrected `A7`). Retrospective `H1`/`H2`/`H3` verification preserves historical outcomes (`H1 p = 0.0625`, `H2 p_holm >= 0.9375`, `H3 p_holm >= 0.65625`).
- **V4 Methodological Boundaries (`results/v4/boundaries/`):** Verified `18/18` frozen 200-tree runs (`split_group_disjoint = True`), explicitly marked `E2, E4, E5, E6` as `unmeasured` in Gap 4 (`12/18`) and Gap 5 (`48/72`), documented `4` reused historical cohorts (`19,215` shared 6-feature groups between `E3` and `E5`, `independent_cohorts_n = 1`), and separated invalid-input handling across unmodified targets (`E3 7/7`, `E5 8/8`), fixed software checks (`18/18` passed `3/3` critical cases), and the Gap 4 archive (`0/14,400` invalid, `NaN`).
- **Still Pending (Blocked on External Data):** Phase 6 prospective external confirmation (`independent_sites = 0`, `confirmation_lock.json` `status = "pending"`) and prospective Phase 7 testing require genuinely new, non-CIC/UNSW/ToN network captures plus locking the 12 parameters in [`confirmation_protocol.yaml`](results/v5/confirmation_protocol.yaml).

## V4.1 reassessment of Gaps 1–3 · 15 December 2026

[Results and reproduction](results/v4/reassessment/README.md) · [All 19 primary comparisons](results/v4/reassessment/tables/outcomes_v4.csv) · [Paper](results/v4/reassessment/publication/QACS_IDS_Paper_V4.pdf) · [Slides](results/v4/reassessment/publication/QACS_IDS_Review_V4.pptx)

This retrospective analysis covers six transfer directions across CIC-IDS2017, UNSW-NB15 and the recovered ToN-IoT network subset. Eighteen runs share target cohorts and reuse some forests. The older two-dataset report below describes a separate release.

| Question | V4 result |
|---|---|
| H1 · Transfer | Mean target macro-F1 fell 29.75 percentage points against correctly paired controls. Two-sided exact p = 0.0625. |
| H2 · Fusion | None of 12 comparisons met the Holm criterion. The rule score tied on every eligible target row. |
| H3 · Referral | None of six comparisons met the Holm criterion. At 80% coverage, error fell from 58.32% to 56.77%, accepted FPR rose from 9.71% to 9.83% and automatic attack recall fell from 12.21% to 9.72%. |

The saved ToN-IoT policies used reversed calibration arguments and tied on every eligible row. The [separate recalibration](results/v4/reassessment/tables/h3_recalibrated_sensitivity.csv) also failed the joint criterion. With only six direction means, the H2 and H3 exact tests cannot reach their first Holm thresholds. Further confirmation requires independent capture data. H4–H8 retain their earlier scope.

## Historical two-dataset evidence · 14 December 2026

Six real E1/E3 runs used 200-tree Random Forests, six ordered features and seeds 11, 22 and 42. Each within-dataset control uses the same fitted model, calibrator and decision threshold as its cross-dataset partner. All results below are unweighted means over three seeds.

| Evaluation | Macro-F1 | Attack recall | All-row FPR | Coverage | Accepted error |
|---|---:|---:|---:|---:|---:|
| E1 · CIC → UNSW | 44.85% | 15.14% | 3.37% | 57.55% | 35.62% |
| WITHIN_E1 · CIC → CIC | 84.54% | 63.34% | 1.74% | 76.29% | 0.90% |
| E3 · UNSW → CIC | 43.46% | 0.26% | 5.14% | 31.58% | 39.58% |
| WITHIN_E3 · UNSW → UNSW | 38.22% | 13.14% | 0.23% | 51.81% | 24.07% |

E3 detects very few attack-labelled flows. Its mean accuracy of 76.21% obscures a mean attack recall of 0.26%. The 5% FPR cap and 80% coverage target apply during source selection. Target FPR and coverage are measured after transfer.

| Gap | Evidence and limits |
|---|---|
| 1 · Transfer | Two of six directions, each with three matched controls. ToN-IoT remains excluded. H1 had six paired measurements, raw p = 0.4375 and Holm-adjusted p = 1.0. |
| 2 · Risk fusion | All 210 ablation rows have defined risk. None of the 12 corrected comparisons supports H2. Source coverage points can yield different realized target coverage. |
| 3 · Selective prediction | 54 rows with saved acceptance masks. At most four matched runs reached 70–90% target coverage at a given cutoff. H3 remains inconclusive. |
| 4 · Robustness | [Full clean audit](results/v3/gap4/GAP4_V3_SCIENTIFIC_VALIDATION_REPORT.md) completed for six models. No new robustness grid. The archived export failed derived-field checks on 14,385 of 14,400 records and is excluded from the release. H4 remains inconclusive. |
| 5 · SHAP reliability | [SHAP audit](results/v3/gap5/GAP5_V3_SCIENTIFIC_VALIDATION_REPORT.md) verified 18 of 24 conditions measured with 2,000 matched pairs each. All 36,000 pairs have a single feature mapping and matched per-run identities. The six valid-adversarial entries are marked `not_run`, leaving H5 inconclusive. |
| 6 · Explanation cost | 18 strategy summaries and 36,000 timings verified. All 6,580 inspected flows received explanations with zero change in flagged fidelity. Only four of six runs met both savings targets. H6 was unsupported. |
| 7 · Isolation | Six sealed schema 2 manifests, six passing leakage audits, 846,996 target predictions and 270 masks replayed or checked. H7 is supported for this four-way path. |
| 8 · Feature compatibility | Both reports have 36 feature rows each, six per run. They record sampled archive members, source and target counts and run identity. The compatibility report also identifies units and conversions. |

[Nine-section review slides](results/v3/QACS_IDS_Review.pptx) cover the eight gaps. The three exploratory cross-benchmark SHAP comparisons each yielded Holm-adjusted p = 0.09375. Clean self-similarity is an identity control.

**The full release gate remains incomplete.** The six completed manifests cover the requested classification stages. Explanation measurements are stored separately under `results/runs/explanations/` with each parent manifest's digest. The historical 100-tree evidence is archived under `results/_archive_100tree/` with a checksum inventory.

**Verification** — 218 tests passed, 8 skipped and 0 failed. One skip covers the four blocked directions. Seven depend on unavailable robustness evidence. The strict `check_outputs.py` gate still reports missing Gaps 4 and 5 evidence.

### Timing results

Each strategy processed the same 2,000 target rows per run. Three seed jobs shared the machine, so the elapsed times reflect concurrent CPU load. The event and risk policies selected the same rows in every run. Savings below compare the risk policy with always-on explanations.

| Run | SHAP time saved | Mean latency saved | Both ≥10% |
|---|---:|---:|---|
| E1 seed 11 | 48.50% | 43.51% | Yes |
| E1 seed 22 | 59.85% | 53.88% | Yes |
| E1 seed 42 | 69.00% | 62.49% | Yes |
| E3 seed 11 | 10.49% | 9.39% | No |
| E3 seed 22 | 66.48% | 57.43% | Yes |
| E3 seed 42 | 6.72% | 4.01% | No |

### How to read the tests

H1–H3 use two-sided paired Wilcoxon tests with Holm adjustment across finite contrasts. The contrast file reports sample sizes and effect directions. Rows labelled `H3_exploratory` show separate comparisons at the nominal source cutoffs, with their own Holm correction. They do not determine H3. The project requires at least five finite pairs. Seeds reuse the same target cohorts, so inference is exploratory. Repeated seeds do not establish generalization to independent datasets.

The two explanation triggers have distinct rules. The event policy explains inspections. The risk policy also explains accepted rows above the explanation threshold. All six runs selected equal inspection and explanation cutoffs. H6 requires full inspection capture, a flagged deletion-fidelity difference of at most 1e-8, and at least 10% savings in both SHAP time and mean total latency in every run.

CIC duration is interpreted as microseconds and converted to seconds. UNSW duration is interpreted as seconds. The mapping aligns CIC forward and backward counts with UNSW source and destination counts. Total packets, packet rate and the directional ratio share the same formulas. These are mapping assumptions. Distribution tests measure shift and cannot establish semantic equivalence on their own. The UNSW archive passed stream listing and SHA-256 verification. It lacks a full CRC check.

### V3 scientific evaluation across six transfer directions

Open the [runnable notebook](notebooks/QACS_IDS_Colab_and_Jupyter.ipynb) or [executed HTML report](notebooks/QACS_IDS_Colab_and_Jupyter.html). **Evaluation overview** summarizes all eight research areas. The [notebook guide](notebooks/README.md) explains how to refresh the results.

- **Cross-benchmark transfer** used 200-tree forests, six shared features and three seeds per direction. The [transfer analysis](results/v3/gap1/GAP1_V3_SCIENTIFIC_VALIDATION_REPORT.md) found a 29.75 percentage point decline in mean macro-F1. The V3 one-sided test gave p = 0.03125. The [V4 two-sided test](results/v4/reassessment/tables/h1_tests.csv) gave p = 0.0625.
- **Three-signal risk fusion** showed no significant advantage after Holm correction across [28 comparisons](results/v3/gap2/GAP2_V3_REPORT.md).
- **Selective prediction** remained inconclusive in the [coverage study](results/v3/gap3/GAP3_V3_SCIENTIFIC_VALIDATION_REPORT.md). The [UNSW to CIC follow-up](results/v3/gap3_ext/GAP3_EXT_V3_REPORT.md) evaluated a separate balanced boosting model.
- **Query-limited robustness** covered all 216 configurations and 43,200 archived observations. The [integrity checks](results/v3/gap4_ext/phase2/integrity_audit_6dir.json) found zero arithmetic errors, budget overruns or duplicate keys. Of the [42 adjusted comparisons](results/v3/gap4_ext/phase5/h4_6dir_statistical_results.csv), 13 fell below 0.05. Inspection reduced silent misses significantly only in E1 and E3.
- **SHAP explanation reliability** covered 72 cells and 54,000 pairs with 200-row training backgrounds. [Both paired analyses](results/v3/gap5_ext/phase4/h5_6dir_statistical_results.csv) found lower explanation stability than the 5% noise control in every direction. The [six-direction report](results/v3/EXTENSION_RESULTS.md) describes the limits of SHAP threshold rounding.
- **Risk-triggered explanation cost and fidelity** covers 3,600 flows. The [timing study](results/v3/gap6/GAP6_V3_REPORT.md) found that the frozen policy saved 82.18% of SHAP time and 81.83% of latency on average, with no measured change in flagged fidelity.
- **Data leakage checks** found no recorded violations across 18 runs. The [protected file audit](results/v3/gap5_ext/manifests/protected_files_verification.json) verified all 164 original files.
- **Feature compatibility** uses a [common mapping](results/v3/gap1/feature_mapping_v3.yaml) of duration, forward and backward packet counts, total packet count, packet rate and the directional packet ratio.

## Run and verify

From the repository root, install the packages in `requirements.txt`. The classification replay and reports read the saved run bundles. Only the training step needs the two ZIP files.

```powershell
python -m pytest -q
python scripts/check_cohorts.py
python scripts/make_tables.py
python scripts/check_outputs.py
```

To reproduce the two-dataset classification run in a fresh results directory, preserve `results/dataset_audit/` and run the following commands. Each training run gets a new ID. The explanation replay reuses its fitted forest and checks the input digests. Publishing rebuilds the shared explanation tables after all six measurements finish.

```powershell
python scripts/run_gap_evidence.py --experiments E1 E3 --seeds 11 22 42 --gaps 2 3 7
python scripts/replay_explanations.py
python scripts/replay_explanations.py --publish
python scripts/make_tables.py
```

See [per-seed metrics](results/tables/main_results.csv), [cohort checks](results/tables/cohort_verification.csv), [hypothesis results](results/tables/hypotheses_outcome.csv) and [individual contrasts](results/tables/hypothesis_contrasts.csv). Runs save `acceptance_masks.npz` with a Boolean vector for each table's `mask_id`. The vector order matches `target_row_index` in the frozen predictions. All gated methods reject hard-invalid rows. The unfiltered RF comparator accepts every row. Zero accepted rows produce undefined risk.

## Project Structure

- `configs/` — YAML configurations for datasets, semantic feature mapping, physical constraints, models, and experiments
- `docs/` — Gap matrix, literature matrix, pre-registered `hypotheses.yaml`, traceability, decisions log, and paper outline
- `src/` — Modular ML/DL implementation (`utils`, `data`, `models`, `defense`, `attacks`, `explainability`, `monitoring`, `evaluation`, `qacs.py`)
- `scripts/` — CLI runners (`run_pair.py`, `run_all.py`, `make_tables.py`, `check_outputs.py`)
- `notebooks/` — Interactive research notebook ([QACS_IDS_Colab_and_Jupyter.ipynb](notebooks/QACS_IDS_Colab_and_Jupyter.ipynb)) and beginner-friendly guide ([notebooks/README.md](notebooks/README.md))
- `tests/` — Unit, leakage, compatibility, end-to-end, and Phase 14 final-gate tests

The real-data paths and CSV member filters are configured in
`configs/dataset_config.yaml`. CSV bytes are streamed from the ZIP archives in
`Data_sets/`; no extracted dataset files are written. Archives using stored
entries with data descriptors are read through the system `tar`/`bsdtar`
command. Each run keeps its split indices and transformer under
`results/runs/gap_evidence/<experiment>_s<seed>/<run_id>/processed/`.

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
recall under the same FPR cap. The current six runs use the default
Macro-F1 objective. Target threshold diagnostics are for reporting only.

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

The controlled E1 threshold change reduces false negatives from 39,935 to 37,619 and increases false positives from 1,179 to 1,716. It improves this one direction and seed's decision trade-off; ROC-AUC and PR-AUC are unchanged. It does not establish a general model improvement or reliable cross-dataset performance. The full diagnosis, confusion matrices, attack-category results, and limitations are in `results/_archive_100tree/reports/results_driven_model_improvement.md`.

Earlier files moved to `results/_archive_100tree/`. Historical seed-11 threshold
experiments used different splits and objectives. The current metrics and paired
controls are listed at the top of this document.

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
