# QACS-IDS notebook guide

The opening analysis reads the [V4.1 reassessment](../results/v4/reassessment/README.md) of H1–H3, including the 19 comparisons and the referral trade-off. Keep `results/v4/reassessment/tables`, `figures` and `manifests` available. The later two-dataset cells describe the earlier release. Their hypothesis table and archive status remain historical.

Open [the notebook](QACS_IDS_Colab_and_Jupyter.ipynb) in JupyterLab or Colab. The report reads saved evidence. Run cells from the top with the repository root available, including `results/tables`, `results/predictions`, `results/graphs` and `results/dataset_audit`. The optional historical section reads `experiments/E1_baseline_v2`.

## Run the report

1. Install dependencies from `requirements.txt` in the notebook environment. Launch `jupyter lab` from the repository directory or open the notebook in Colab with the project folder available on Drive.
2. Run the setup cell. It finds the root directory, imports libraries and mounts Drive when running in Colab.
3. Inspect the source and target counts, matched controls and per-seed confusion matrices. Review the differences between requested and achieved coverage.
4. Compare the [hypothesis results](../results/tables/hypotheses_outcome.csv) with the [individual comparisons](../results/tables/hypothesis_contrasts.csv). Missing measurements remain visible. The [root README](../README.md) describes how to replay and verify model outputs.

## Two-dataset evidence · 14 December 2026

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
| 4 · Robustness | [Full clean audit](../results/v3/gap4/GAP4_V3_SCIENTIFIC_VALIDATION_REPORT.md) completed for six models. No new robustness grid. The archived export failed derived-field checks on 14,385 of 14,400 records and is excluded from the release. H4 remains inconclusive. |
| 5 · SHAP reliability | [SHAP audit](../results/v3/gap5/GAP5_V3_SCIENTIFIC_VALIDATION_REPORT.md) verified 18 of 24 conditions measured with 2,000 matched pairs each. All 36,000 pairs have a single feature mapping and matched per-run identities. The six valid-adversarial entries are marked `not_run`, leaving H5 inconclusive. |
| 6 · Explanation cost | 18 strategy summaries and 36,000 timings verified. All 6,580 inspected flows received explanations with zero change in flagged fidelity. Only four of six runs met both savings targets. H6 was unsupported. |
| 7 · Isolation | Six sealed schema 2 manifests, six passing leakage audits, 846,996 target predictions and 270 masks replayed or checked. H7 is supported for this four-way path. |
| 8 · Feature compatibility | Both reports have 36 feature rows each, six per run. They record sampled archive members, source and target counts and run identity. The compatibility report also identifies units and conversions. |

[Nine-section review slides](../results/v3/QACS_IDS_Review.pptx) cover the eight gaps. The three exploratory cross-benchmark SHAP comparisons each yielded Holm-adjusted p = 0.09375. Clean self-similarity is an identity control.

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

## How the model makes decisions

The grouped source split targets 60% training, 10% calibration, 10% selection and 20% final validation. Groups of identical rows stay together, so realized counts vary. Only the training partition fits the transformer and forest. Calibration fits isotonic probabilities. Selection chooses model and gate thresholds, and final validation provides the within-dataset control.

Each decision combines uncertainty, distance from the source training distribution and constraint violations. The gate accepts a flow when risk is within the selected cutoff and the flow passes hard validity rules. The remaining flows go to inspection. The notebook reports how many predictions the system accepts alongside their error rate.

## Datasets and archive checks

| Dataset | Archive File (`Data_sets/`) | Size | Role in Project | Integrity Status |
|---|---|---:|---|---|
| **CIC-IDS2017** | `CIC-IDS2017.zip` | 235.1 MB | Source in `E1` (`cic -> unsw`); Target in `E3` (`unsw -> cic`). Has 8 CSVs; lacks `Protocol` column. | **Valid** (`crc_passed`) |
| **UNSW-NB15** | `UNSW-NB15.zip` | 20.62 GB | Official training CSV as `E3` source; official testing CSV (82,332 rows) as `E1` target. | **Valid** (`stream_listing_passed`, 739 entries via `bsdtar`/`tar`) |
| **ToN-IoT (Network)** | `ToN-IoT.zip` | 21.46 GB | Intended for `E2`, `E4`, `E5`, `E6`. | **BLOCKED** (`stream_listing_FAILED`: truncated after 1,127 entries) |
| **Synthetic Smoke Data** | Generated in-memory (`src/data/synthetic.py`) | — | Fast CI/testing & Colab smoke demos (never mixed with real benchmarks). | **Valid** (smoke only) |
