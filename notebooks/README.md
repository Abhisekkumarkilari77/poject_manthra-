# Extended QACS-IDS — Complete Guide, Tech Stack & Verified Outputs

> **Note:** This is the expanded, beginner-friendly guide for [QACS_IDS_Colab_and_Jupyter.ipynb](QACS_IDS_Colab_and_Jupyter.ipynb). The root [README.md](../README.md) has been left unchanged. For the full phase-by-phase engineering & bug audit, see [ALL_PHASE_DATA.md](../ALL_PHASE_DATA.md).

## Table of Contents
1. [What Is This Project? (Plain-English Overview)](#1-what-is-this-project-plain-english-overview)
2. [How to Run (Local Jupyter & Google Colab)](#2-how-to-run-local-jupyter--google-colab)
3. [How the System Works (Step-by-Step Pipeline)](#3-how-the-system-works-step-by-step-pipeline)
4. [Datasets Used & Archive Integrity](#4-datasets-used--archive-integrity)
5. [Complete Tech Stack & Module Map](#5-complete-tech-stack--module-map)
6. [All Experiments (`E1`–`E6`) Accuracy & Metrics](#6-all-experiments-e1e6-accuracy--metrics)
7. [Research Gaps (`Gap 1`–`Gap 8`): Status, Why & How to Fix](#7-research-gaps-gap-1gap-8-status-why--how-to-fix)
8. [Detailed Verified Outputs by Gap & Phase](#8-detailed-verified-outputs-by-gap--phase)
9. [Hypotheses (`H1`–`H7`) & Generated Plots](#9-hypotheses-h1h7--generated-plots)

---

## 1. What Is This Project? (Plain-English Overview)

Imagine you train an AI security guard (an **Intrusion Detection System / IDS**) to detect cyberattacks on **Network A** (say, a university lab network). It scores **99.5% accuracy** on Network A. Then you deploy that exact same AI guard on **Network B** (a different company network) without retraining it. Suddenly, its attack detection drops to **12%–17%** — it misses most real attacks or floods analysts with false alarms!

**Why does that happen?**
1. Different networks record traffic using different tools (`CICFlowMeter`, `Argus/Bro`, `Zeek`), different units (microseconds vs. seconds), and different column names.
2. Normal traffic and attack patterns look completely different across networks (**domain shift**).
3. Attackers can slightly tweak packet counts or flow durations (**adversarial attacks**) to fool the AI without breaking network rules.
4. Explainability tools like **SHAP** are too slow to run on every single network packet at high speed, and explanations themselves can be fooled.

**Extended QACS-IDS** (*Quality-Aware Cross-Benchmark Selective Intrusion Detection System*) solves this by building an **honest, leakage-free, self-aware AI security pipeline** that:
- **Refuses to guess blindly:** When a network flow looks uncertain, unfamiliar, or physically invalid, QACS-IDS flags it for human inspection (**Inspect**) instead of silently letting an attack pass (**Accept**).
- **Never cheats:** Every preprocessing step, scaler, model, calibrator, and threshold is fitted **strictly on the source dataset** — target test labels are never touched during training or tuning.
- **Explains only when needed:** Instead of running slow SHAP explanations on 100% of traffic, it triggers SHAP **only when risk is high or a flow is flagged for inspection**, cutting compute time by ~33%–56% while explaining 100% of suspicious flows.

---

## 2. How to Run (Local Jupyter & Google Colab)

### Local Jupyter
1. From the repository root (`d:\final_year_sample`):
   ```bash
   jupyter lab
   # or: jupyter notebook
   ```
2. Open [QACS_IDS_Colab_and_Jupyter.ipynb](QACS_IDS_Colab_and_Jupyter.ipynb) and run cells top-to-bottom. Cell 1 automatically detects the repo root and sets `cwd` and `sys.path`.

### Google Colab
1. Clone from GitHub (or mount Google Drive):
   ```bash
   !git clone https://github.com/Abhisekkumarkilari77/poject_manthra-.git /content/final_year_sample
   ```
2. Open `notebooks/QACS_IDS_Colab_and_Jupyter.ipynb` in Colab and run the setup cells (installs `requirements.txt` and `libarchive-tools` / `bsdtar` for streaming UNSW-NB15 ZIPs on Linux).
3. Run the **Synthetic End-to-End Demo** (fast, no external ZIPs needed) or the **Real-Data Pipeline** (with `Data_sets/` linked from Google Drive).

---

## 3. How the System Works (Step-by-Step Pipeline)

```mermaid
flowchart LR
    A["1. Raw ZIP Archives<br/>(CIC, UNSW, ToN-IoT)"] --> B["2. Streaming Reader<br/>(No Disk Extraction)"]
    B --> C["3. Semantic Feature Mapping<br/>(Shared Units & Columns)"]
    C --> D["4. Leakage-Free 4-Way Split<br/>(Source Only + FrozenPipeline)"]
    D --> E["5. ML Model + Calibration<br/>(RF + Isotonic/Platt)"]
    E --> F["6. 3-Signal Risk Engine<br/>U(x) + D(x) + V(x) -> R(x)"]
    F --> G{"7. Selective Gate<br/>R(x) <= tau & valid?"}
    G -- Yes --> H["ACCEPT Prediction"]
    G -- No --> I["INSPECT + Trigger SHAP"]
    F --> J["8. Black-Box Attacks &<br/>SHAP Reliability Monitor"]
```

1. **Streaming Ingestion (`src/data/ingestion.py`):** Reads 20+ GB `.zip` archives line-by-line in chunks without extracting them to disk, downcasts numbers to `float32`/`int32` to save RAM, and takes a reproducible bounded sample (`200,000` rows max).
2. **Semantic Feature Mapping (`src/data/feature_mapping.py`):** Matches equivalent columns across datasets (e.g., converts CIC `Flow Duration` from microseconds to seconds using `1e-6`), excludes unverified features, and computes derived rates (`total_packets`, `packet_rate`, `fwd_bwd_pkt_ratio`).
3. **Leakage-Free Splitting (`src/data/preprocessing.py`, `src/utils/leakage.py`):** Groups identical flows together so duplicates never leak between train/test, splits source data 4 ways (`60%` train, `10%` calibration, `10%` selection, `20%` final validation), and freezes the scaler/imputer (`FrozenPipeline`).
4. **Model Training & Calibration (`src/models/`):** Trains a balanced `RandomForestClassifier` (plus baselines: DecisionTree, LogReg, LinearSVC, PyTorch MLP, StackingEnsemble), calibrates probabilities (`ProbCalibrator`), and picks the decision threshold on source validation under a strict **5% False Positive Rate (FPR) cap**.
5. **Three-Signal Risk Engine (`src/defense/` & `src/qacs.py`):**
   - **$U(x)$ — Predictive Uncertainty (`uncertainty.py`):** Binary Shannon entropy of the predicted probability.
   - **$D(x)$ — Domain Unfamiliarity (`domain_score.py`):** 5-NN distance (or Autoencoder error) to normal training traffic, normalized by the 99th percentile on source validation.
   - **$V(x)$ — Physical Constraint Validity (`constraints.py`):** Checks rules in `configs/constraints.yaml` (e.g., `flow_duration_s >= 0`, `fwd_packets >= 0`, `known_protocol`). Critical violations set `hard_invalid = True`.
   - Fuses into $R(x) = w_u U(x) + w_d D(x) + w_v V(x)$ with weights $(w_u, w_d, w_v)$ and threshold $\tau$ calibrated on source validation.
6. **Selective Gate (`selective_gate.py`):** Accepts predictions only when `R(x) <= tau` and `not hard_invalid`; otherwise sends them to `Inspect`.
7. **Adversarial Robustness (`src/attacks/`):** Tests `transfer` (FGSM on a source-trained PyTorch surrogate), `score` (hill-climbing on $P(\text{attack})$), and `label` (label-only search) across query budgets `25, 50, 100, 250` on `200` attack flows.
8. **SHAP Reliability & Risk-Triggered XAI (`src/explainability/`, `src/evaluation/`):** Measures TreeSHAP stability, k-NN consistency, and deletion fidelity across 4 conditions, and benchmarks `always_on` vs. `risk_triggered` vs. `event_triggered` latency and RSS memory.

---

## 4. Datasets Used & Archive Integrity

| Dataset | Archive File (`Data_sets/`) | Size | Role in Project | Integrity Status |
|---|---|---:|---|---|
| **CIC-IDS2017** | `MachineLearningCSV.zip` | 235.1 MB | Source in `E1` (`cic -> unsw`); Target in `E3` (`unsw -> cic`). Has 8 CSVs; lacks `Protocol` column. | **Valid** (`crc_passed`) |
| **UNSW-NB15** | `OneDrive_2026-11-21.zip` | 20.62 GB | Official training CSV as `E3` source; official testing CSV (82,332 rows) as `E1` target. | **Valid** (`stream_listing_passed`, 739 entries via `bsdtar`/`tar`) |
| **ToN-IoT (Network)** | `OneDrive_2026-11-21 (1).zip` | 21.46 GB | Intended for `E2`, `E4`, `E5`, `E6`. | **BLOCKED** (`stream_listing_FAILED`: truncated after 1,127 entries) |
| **Synthetic Smoke Data** | Generated in-memory (`src/data/synthetic.py`) | — | Fast CI/testing & Colab smoke demos (never mixed with real benchmarks). | **Valid** (smoke only) |

---

## 5. Complete Tech Stack & Module Map

### Tech Stack
| Technology / Library | Purpose in This Project | Where It Is Used |
|---|---|---|
| **Python 3.11+** | Core runtime language | Entire repository |
| **NumPy (`>=1.24.0`)** | Fast vectorized math, quantile calculations, array downcasting | All `src/` modules |
| **Pandas (`>=2.0.0`)** | Chunked CSV parsing, DataFrame harmonisation, `eval()` constraint rules, CSV tables | `src/data/`, `src/defense/constraints.py`, `scripts/` |
| **scikit-learn (`>=1.3.0`)** | `RandomForestClassifier`, `ExtraTrees`, `HistGradientBoosting`, `LogisticRegression`, `LinearSVC`, `NearestNeighbors` (KD-tree), `RobustScaler`, `SimpleImputer`, `IsotonicRegression` | `src/models/`, `src/defense/domain_score.py`, `src/data/preprocessing.py` |
| **PyTorch (`>=2.1.0`)** | Tabular `MLP` classifier, `AEDomainScore` Autoencoder, and FGSM `transfer_attack` surrogate | `src/models/dl_models.py`, `src/defense/domain_score.py`, `src/attacks/transfer_attack.py` |
| **SHAP (`>=0.44.0`)** | Exact interventional `TreeExplainer` for Random Forest feature attributions | `src/explainability/shap_explainer.py`, `explanation_trigger.py` |
| **stream-unzip (`>=0.0.99`) & `bsdtar`/`tar`** | Streams 20+ GB ZIP archives directly into memory without disk extraction | `src/data/ingestion.py` |
| **SciPy & statsmodels** | Two-sample KS drift test, Spearman rank correlation, paired Wilcoxon tests, Holm-Bonferroni correction | `src/evaluation/statistical_tests.py`, `src/monitoring/population_drift.py`, `src/explainability/reliability.py` |
| **Matplotlib & Seaborn** | Publication-grade PNG figures | `src/evaluation/plotting.py` |
| **Joblib & PyYAML** | Model/preprocessor serialization (`.joblib`) and declarative configs (`.yaml`) | `src/qacs.py`, `configs/*.yaml` |
| **psutil & tqdm** | Live process RSS memory sampling (1 ms polling) and progress bars | `src/evaluation/latency_profiler.py` |
| **pytest (`>=7.4.0`)** | Automated unit, leakage-guard, accounting, and final-gate regression testing | `tests/` (17 test files) |

### Module Map
| Folder / File | Responsibility |
|---|---|
| `configs/` | `dataset_config.yaml`, `feature_mapping.yaml`, `constraints.yaml`, `model_config.yaml`, `experiment_config.yaml` |
| `src/qacs.py` | `QACSIDS` orchestrator combining preprocessor, classifier, calibrator, $U/D/V$ signals, selective gate, and bundle saver |
| `src/utils/` | `leakage.py` (`DataSplit`, `FrozenPipeline`, `leakage_report`), `experiment_manifest.py` (SHA-256 run provenance), `io.py`, `seed.py` |
| `src/data/` | `ingestion.py`, `feature_mapping.py`, `preprocessing.py`, `stratified_sampling.py`, `alignment.py`, `validation.py`, `synthetic.py` |
| `src/models/` | `baselines.py`, `random_forest.py`, `dl_models.py`, `ensemble.py`, `calibration.py` |
| `src/defense/` | `uncertainty.py` ($U$), `domain_score.py` ($D$), `constraints.py` ($V$), `risk_fusion.py` ($R$ & $\tau$), `selective_gate.py` |
| `src/attacks/` | `query_budget.py`, `attack_evaluation.py`, `transfer_attack.py`, `score_attack.py`, `label_attack.py`, `attack_checkpoint.py` |
| `src/explainability/` | `shap_explainer.py`, `reliability.py`, `shap_conditions.py`, `shap_pairing.py`, `explanation_trigger.py` |
| `src/monitoring/` | `population_drift.py` (`WindowDriftMonitor` using PSI & KS) |
| `src/evaluation/` | `ablation.py`, `metrics.py`, `latency_profiler.py`, `statistical_tests.py`, `plotting.py`, `evidence_validator.py` |
| `scripts/` | `run_pair.py`, `run_all.py`, `run_gap_evidence.py`, `make_tables.py`, `check_outputs.py`, `smoke_test.py`, phase studies |
| `notebooks/` | [QACS_IDS_Colab_and_Jupyter.ipynb](QACS_IDS_Colab_and_Jupyter.ipynb) & this guide |
| `tests/` | 17 test modules (`151 passed, 1 skipped` in `pytest -q`) |

---

## 6. All Experiments (`E1`–`E6`) Accuracy & Metrics

### Summary Across Directions (`results/tables/main_summary.csv`)
| Experiment | Source → Target | Seeds | Macro-F1 (Mean ± SD) | Selective Risk (Mean) | Coverage (Mean) | Accepted FPR (Mean) |
|---|---|---:|---:|---:|---:|---:|
| **E1** | `cic -> unsw` | 3 | `0.4488 ± 0.0464` | `0.3384` | `0.5526` | `0.0091` |
| **E3** | `unsw -> cic` | 3 | `0.4480 ± 0.0071` | `0.3295` | `0.2994` | `0.1684` |
| **WITHIN_E1** | `cic -> cic` | 2 | `0.9951 ± 0.0023` | `0.0015` | `0.9100` | `0.0000` |
| **WITHIN_E3** | `unsw -> unsw` | 2 | `0.9946 ± 0.0077` | `0.0050` | `1.0000` | `0.0039` |

### Per-Seed & Historical Accuracy (`results/tables/main_results.csv` & `README.md`)
| Experiment | Direction / Variant | Seed | Accuracy | Precision | Macro-F1 | Attack Recall | FPR | ROC-AUC | PR-AUC | Selective Risk | Coverage | Accepted FPR | Leakage |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **WITHIN_E1** | `cic -> cic` | 11 | `99.50%` | `99.02%` | `99.34%` | `99.02%` | `0.34%` | `99.50%` | `99.26%` | `0.0030` | `82.50%` | `0.00%` | `PASS` |
| **WITHIN_E1** | `cic -> cic` | 22 | `99.75%` | `100.00%` | `99.67%` | `99.03%` | `0.00%` | `100.00%` | `99.99%` | `0.0000` | `99.50%` | `0.00%` | `PASS` |
| **WITHIN_E3** | `unsw -> unsw` | 11 | `99.00%` | `98.61%` | `98.91%` | `98.61%` | `0.78%` | `99.98%` | `99.96%` | `0.0100` | `100.00%` | `0.78%` | `PASS` |
| **WITHIN_E3** | `unsw -> unsw` | 22 | `100.00%` | `100.00%` | `100.00%` | `100.00%` | `0.00%` | `100.00%` | `100.00%` | `0.0000` | `100.00%` | `0.00%` | `PASS` |
| **E1** | `cic -> unsw` | 11 | `55.06%` | `86.63%` | `50.24%` | `21.74%` | `4.11%` | `73.72%` | `74.36%` | `0.3263` | `55.47%` | `1.46%` | `PASS` |
| **E1** | `cic -> unsw` | 22 | `50.16%` | `83.19%` | `42.21%` | `11.87%` | `2.94%` | `71.60%` | `73.07%` | `0.3463` | `54.47%` | `0.64%` | `PASS` |
| **E1** | `cic -> unsw` | 42 | `50.15%` | `83.14%` | `42.20%` | `11.87%` | `2.95%` | `72.21%` | `73.40%` | `0.3425` | `55.83%` | `0.63%` | `PASS` |
| **E1-FE2** | `cic -> unsw` (extended) | 11 | `53.30%` | — | `47.96%` | `19.33%` | `5.09%` | — | — | — | — | — | `PASS` |
| **E1-CW** | `cic -> unsw` (`balanced_subsample`) | 11 | `53.28%` | — | `47.93%` | `19.29%` | `5.08%` | — | — | — | — | — | `PASS` |
| **E3** | `unsw -> cic` | 11 | `80.07%` | `0.00%` | `44.47%` | `0.00%` | `0.27%` | `43.34%` | `16.95%` | `0.3945` | `4.06%` | `8.09%` | `PASS` |
| **E3** | `unsw -> cic` | 22 | `79.57%` | `0.21%` | `44.32%` | `0.01%` | `0.90%` | `39.73%` | `16.42%` | `0.1480` | `43.26%` | `1.92%` | `PASS` |
| **E3** | `unsw -> cic` | 42 | `67.63%` | `12.02%` | `45.61%` | `10.16%` | `18.26%` | `40.17%` | `16.47%` | `0.4460` | `42.50%` | `40.50%` | `PASS` |
| **E2** | `cic -> ton` | — | **BLOCKED** | — | — | — | — | — | — | — | — | — | — |
| **E4** | `unsw -> ton` | — | **BLOCKED** | — | — | — | — | — | — | — | — | — | — |
| **E5** | `ton -> cic` | — | **BLOCKED** | — | — | — | — | — | — | — | — | — | — |
| **E6** | `ton -> unsw` | — | **BLOCKED** | — | — | — | — | — | — | — | — | — | — |

---

## 7. Research Gaps (`Gap 1`–`Gap 8`): Status, Why & How to Fix

| Gap | Name | Status | Why (If Not Filled) | How to Fix / Complete |
|---|---|---|---|---|
| **Gap 1** | Cross-benchmark generalisation (6 directions) | **Not Filled (Partial — 2/6)** | `E1` and `E3` are complete. **`E2, E4, E5, E6`** are blocked because ToN-IoT's ZIP archive is truncated after 1,127 entries. | Replace `Data_sets/OneDrive_2026-11-21 (1).zip`, run `validation_cli --all --archive-only`, verify ToN features in `feature_mapping.yaml`, unblock `ton`, and run `run_all.py`. |
| **Gap 2** | Three-signal risk engine ($U, D, V$) | **Filled** | Complete across `E1` & `E3` (seeds `11, 22, 42`, ablations `A1`–`A7`). | — |
| **Gap 3** | Selective prediction (Accept / Inspect) | **Filled** | Complete across `E1` & `E3` (seeds `11, 22, 42`). | — |
| **Gap 4** | Query-limited black-box robustness | **Filled** | All **72/72** `E1` & `E3` configs complete. *(Note: `E3` had 0% valid perturbations due to Gap 5 bug below.)* | Fixed together with Gap 5 below. |
| **Gap 5** | SHAP reliability monitoring | **Not Filled (Partial — 21/24)** | **`E3` `valid_adversarial` (seeds `11, 22, 42`) has `0` pairs** because `scripts/run_gap_evidence.py` loaded `[src]` alone instead of `[src, tgt]`, pulling `protocol` into `E3` which became `null` on CIC and failed `known_protocol` (`V=0.25 != 0.0`). | In `scripts/run_gap_evidence.py`, resolve `pair_features = resolve_common_features(mapping, [src, tgt], allow_unverified=synthetic)` and pass `features_by_dataset`. Then re-run `E3` (`--gaps 4 5 6`), `make_tables.py`, and `check_outputs.py`. |
| **Gap 6** | Risk-triggered explanation latency | **Filled** | All **18/18** `E1` & `E3` strategy rows complete. | — |
| **Gap 7** | Leakage-free source-only calibration | **Filled** | All saved `E1` & `E3` audits pass (`passed=True`, `0` violations). | — |
| **Gap 8** | Semantic feature compatibility | **Filled** | Verified mappings & compatibility checks recorded. | — |

---

## 8. Detailed Verified Outputs by Gap & Phase

### 8.1 Test Suite (`pytest -q`)
- **Result:** `151 passed, 1 skipped, 3 warnings` (28.53s)

### 8.2 Gap 2 — Risk Engine Ablations at `target_coverage = 0.8` (`ablation_results.csv`, 210 rows)
| Experiment | `A1_U_only` | `A2_D_only` | `A3_V_only` | `A4_U_D` | `A5_U_V` | `A6_D_V` | `A7_U_D_V` (Full QACS) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **E1** (`cic -> unsw`) | `0.3618` | `0.4233` | `0.4821` | `0.3604` | `0.3618` | `0.4448` | **`0.3384`** *(lowest risk)* |
| **E3** (`unsw -> cic`) | `0.2632` | `0.1969` | `0.2028` | `0.2371` | `0.4115` | `0.1607` | `0.3295` *(inflated by `protocol: null`)* |

### 8.3 Gap 3 — Selective Prediction Comparison at `target_coverage = 0.8` (`selective_results.csv`, 54 rows)
| Experiment | Method | Selective Risk | Achieved Coverage | Accepted FPR |
|---|---|---:|---:|---:|
| **E1** | `qacs_three_signal` | **`0.3384`** | `0.5526` | `0.0091` |
| **E1** | `uncertainty_only` | `0.3618` | `0.6055` | `0.0088` |
| **E3** | `qacs_three_signal` | `0.3295` | `0.2994` | `0.1684` |
| **E3** | `uncertainty_only` | `0.2632` | `0.6120` | `0.1238` |

### 8.4 Gap 4 — Black-Box Adversarial Summary (`attack_summary.csv` & `attack_validity.csv`, 72 rows)
| Experiment | Seed | Configs | Mean Valid Evasion Rate | Mean Inspect Rate | Mean Valid Perturbation Rate | Max Mean Queries |
|---|---:|---:|---:|---:|---:|---:|
| E1 | 11 | 12 | `0.3479` | `0.6521` | `1.0000` | `134.805` |
| E1 | 22 | 12 | `0.3812` | `0.6188` | `1.0000` | `126.310` |
| E1 | 42 | 12 | `0.4913` | `0.5088` | `1.0000` | `112.470` |
| E3 | 11 | 12 | `0.0000` | `1.0000` | `0.0000` | `0.000` |
| E3 | 22 | 12 | `0.0000` | `1.0000` | `0.0000` | `0.000` |
| E3 | 42 | 12 | `0.0000` | `1.0000` | `0.0000` | `0.000` |

### 8.5 Gap 5 — SHAP Reliability Summary (`shap_reliability_summary.csv`, 24 rows)
| Experiment | Condition | Seeds | Stability Cosine | Stability Overlap@5 | Consistency Cosine | Fidelity Gap | Mean Matched Pairs |
|---|---|---:|---:|---:|---:|---:|---:|
| E1 | `clean_source` | 3 | `1.0000` | `1.0000` | `0.9347` | `0.0484` | `2000.0` |
| E1 | `cross_benchmark` | 3 | `0.7741` | `0.9382` | `0.9827` | `0.0112` | `2000.0` |
| E1 | `small_noise` | 3 | `0.9378` | `0.9539` | `0.9183` | `0.0492` | `2000.0` |
| E1 | `valid_adversarial` | 3 | `0.8806` | `0.9031` | `0.9779` | `0.0100` | `1799.7` |
| E3 | `clean_source` | 3 | `1.0000` | `1.0000` | `0.9875` | `0.0470` | `2000.0` |
| E3 | `cross_benchmark` | 3 | `0.5685` | `0.7587` | `0.9103` | `0.0912` | `2000.0` |
| E3 | `small_noise` | 3 | `0.9515` | `0.9552` | `0.9595` | `0.0559` | `2000.0` |
| E3 | `valid_adversarial` | 3 | `NaN` | `NaN` | `NaN` | `NaN` | `0.0` *(pending `run_gap_evidence.py` `[src, tgt]` fix)* |

### 8.6 Gap 6 — Risk-Triggered XAI Latency (`xai_latency_summary.csv`, 18 rows)
| Experiment | Strategy | Seeds | Mean SHAP Time (s) | Mean Latency (ms) | P50 (ms) | P95 (ms) | P99 (ms) | % Explained | Peak RSS (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E1 | `always_on` | 3 | `179.90` | `126.61` | `126.86` | `149.65` | `187.88` | `100.0%` | `648.4` |
| E1 | `event_triggered` | 3 | `77.48` | `76.34` | `45.44` | `148.36` | `193.02` | `43.8%` | `651.9` |
| E1 | `risk_triggered` | 3 | `78.52` | `77.41` | `42.59` | `138.45` | `157.65` | `43.8%` | `650.1` |
| E3 | `always_on` | 3 | `160.92` | `161.94` | `158.17` | `204.10` | `241.64` | `100.0%` | `698.1` |
| E3 | `event_triggered` | 3 | `109.45` | `137.65` | `143.81` | `198.21` | `235.08` | `69.7%` | `688.4` |
| E3 | `risk_triggered` | 3 | `107.36` | `133.26` | `141.64` | `188.94` | `221.13` | `69.7%` | `696.6` |

### 8.7 Gap 7 & Gap 8 — Leakage Audits, Run Manifests & Feature Shift
- **Gap 7 (`results/tables/leakage_audit_summary.csv`):** All **7/7** audit files (`E1-FE2_s11`, `E1_s{11,22,42}`, `E3_s{11,22,42}`) report `passed=True`, `n_violations=0`. All **6/6** latest `results/manifests/*.json` have `status="completed"` and `34` registered SHA-256 `output_hashes`.
- **Gap 8 (`results/tables/feature_compatibility.csv` & `main_results.csv`):**
  - `E1` (`cic -> unsw`, 6 features): `mean_psi = 1.913–2.066`, `mean_ks = 0.375–0.394`
  - `E3` (`unsw -> cic`, 7 features in `run_gap_evidence.py`): `mean_psi = 1.433–1.579`, `mean_ks = 0.476–0.482`

---

## 9. Hypotheses (`H1`–`H7`) & Generated Plots

### Pre-Registered Hypotheses (`results/tables/hypotheses_outcome.csv`)
| ID | Gap | Outcome | Evidence |
|---|---|---|---|
| **H1** | 1 | `inconclusive (insufficient pairs)` | `mean_diff=-0.5417, n=4` |
| **H2** | 2 | `inconclusive (insufficient pairs)` | `U_only - A7 risk diff=0.0233` |
| **H3** | 3 | `not supported / inconclusive` | `RF - QACS@0.8 risk diff=0.0283` (`p_adj_holm=0.6875`) |
| **H4** | 4 | `supported` | `valid evasion by budget={25: 0.194, 50: 0.203, 100: 0.203, 250: 0.214}` |
| **H5** | 5 | `supported` | `stability_cosine={'clean_source': 1.0, 'cross_benchmark': 0.671, 'small_noise': 0.945, 'valid_adversarial': 0.881}` |
| **H6** | 6 | `supported` | `always_on=154.7776s vs risk_triggered=87.6878s` |
| **H7** | 7, 8 | `supported` | `7 audit files passed=True` |

### Generated Plots (`results/graphs/`)
- `cross_benchmark_macro_f1.png`, `cross_benchmark_recall_fpr.png`
- `risk_coverage_E1_s{11,22,42}.png`, `risk_coverage_E3_s{11,22,42}.png`
- `attack_vs_budget.png`, `attack_success_by_seed.png`, `attack_success_by_experiment.png`, `valid_vs_invalid_perturbations.png`
- `shap_reliability.png`, `shap_stability_by_condition.png`, `shap_fidelity_by_condition.png`
- `xai_latency.png`, `xai_latency_by_seed.png`, `xai_capture_vs_budget.png`
