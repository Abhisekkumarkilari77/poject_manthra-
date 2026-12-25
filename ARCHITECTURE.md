# Architecture of the two-dataset system

```mermaid
flowchart LR
  A[CIC-IDS2017] --> C[Shared flow table]
  B[UNSW-NB15] --> C
  C --> D[13 shared features]
  D --> E[Train models]
  E --> F[Lock with hashes]
  F --> G[Base study: G1 to G11]
  F --> H[Final study: G5, G9, G11]
  F --> K[Completion study: revised claims]
  G --> R[Gap table, reports, paper]
  H --> R
  K --> R
  G --> I[API and dashboard]
```

## Folders

```text
final_year_sample/
├── Data_sets/              raw datasets (not in Git)
├── configs/                study rules and limits, fixed before each test
│   ├── xids.yaml               base study
│   ├── xids_gaps*.yaml         G2, G3, G4, G6, G7
│   ├── xids_adapt*.yaml        G1 with few labels
│   ├── xids_harmonize*.yaml    G8
│   ├── xids_confirm.yaml       G2 and G8 on new seeds
│   ├── xids_final.yaml         G5, G9, G11
│   ├── xids_completion.yaml    revised claims
│   └── xids_recovery_v1.yaml   exploratory follow-up
├── src/
│   ├── xids/               the system (see the next table)
│   ├── data/               byte conversion for both datasets
│   ├── monitoring/         population drift measure
│   └── utils/              label sealing and leakage checks
├── scripts/                run studies, build tables, reports and paper
├── tests/xids/             all tests
├── results/
│   ├── xids/               active results
│   │   ├── data/               prepared flows (large files not in Git)
│   │   ├── models/             trained base models
│   │   ├── summary/            tables, used by the dashboard
│   │   ├── gaps/               G2, G3, G4, G6, G7
│   │   ├── fewshot/            G1 and G8
│   │   ├── final/              final study, models and figures
│   │   ├── completion/         completion study and its predictions
│   │   ├── recovery_v1/        exploratory study for G1, G2, G8, G10
│   │   └── backup_*/           local model backups (not in Git)
│   └── other folders       older versions, kept as history
├── docs/                   paper (HTML and PDF) and templates
├── notebooks/              older work, kept as history
├── RESEARCH_GAPS.md        status of all gaps
├── PROJECT_STATUS.md       project overview
└── FINAL_*.md, FINAL_*.csv final reports
```

## Code

| Part | File |
|---|---|
| Dataset adapters, cleaning, splits | `src/xids/data.py` |
| Shared features and valid flow changes | `src/xids/features.py` |
| Baselines, joint network, calibration, metrics | `src/xids/models.py` |
| Adversarial training and loss weighting | `src/xids/robust.py` |
| Holdout access and final measurements | `src/xids/final.py` |
| Risk signals, fusion and abstention | `src/xids/risk.py` |
| Drift measures and ADWIN | `src/xids/drift.py` |
| SHAP values and similarity | `src/xids/explain.py` |
| Exploratory methods for G1, G2, G8, G10 (not used by the dashboard) | `src/xids/recovery/` |
| API and dashboard | `src/xids/api.py`, `src/xids/dashboard.html` |

## Scripts

| Step | File |
|---|---|
| Base study: train, lock, evaluate | `scripts/run_xids.py` |
| Robustness, drift, explanations, ablation | `scripts/run_xids_analysis.py`, `scripts/run_xids_ablation.py` |
| Gap tests | `scripts/run_xids_gaps.py`, `scripts/run_xids_gaps_v2.py`, `scripts/run_xids_gaps_v3.py` |
| G1 with few labels, G8 feature choice | `scripts/run_xids_adapt.py`, `scripts/run_xids_adapt_v2.py`, `scripts/run_xids_harmonize.py` |
| Final study | `scripts/run_xids_final.py`, `scripts/analyse_xids_final.py`, `scripts/audit_xids_final.py`, `scripts/stress_xids_final.py` |
| Completion study | `scripts/explore_xids_completion.py`, `scripts/run_xids_completion.py`, `scripts/completion_results.py` |
| Recovery study | `scripts/run_xids_recovery.py`, `scripts/audit_xids_recovery.py`, `scripts/diagnose_xids_recovery.py`, `scripts/check_xids_recovery_copies.py`, `scripts/report_xids_recovery.py` |
| Tables, gap status, reports, figures | `scripts/summarize_xids.py`, `scripts/gaps_xids.py`, `scripts/report_xids.py`, `scripts/write_xids_final_reports.py`, `scripts/figures_xids_final.py` |
| Paper | `scripts/build_paper.py` |

Files with a hash in a `lock.json` must not be edited. The final and completion test labels were each opened once, and the scripts refuse to open them again.

Each gap from G1 to G11 is listed with its result in [RESEARCH_GAPS.md](RESEARCH_GAPS.md).

Reused from the existing project: `src/data/ip_bytes.py`, `src/utils/label_vault.py`, `src/utils/leakage.py` and `src/monitoring/population_drift.py`.

## Run the application

```powershell
python -m src.xids.api
```

Open http://localhost:8017. It listens on this computer only and has no login, so do not expose it to a network.

| Endpoint | Purpose |
|---|---|
| `GET /api/datasets`, `/api/features`, `/api/models` | Dataset records, feature contract, trained models |
| `POST /api/train`, `GET /api/train/{job}` | Retrain in a separate folder and follow progress |
| `POST /api/predict`, `/api/predict/csv` | Classify flows |
| `POST /api/explain` | SHAP values for one flow |
| `GET /api/evaluate/cross-dataset`, `/api/robustness`, `/api/drift`, `/api/explanations`, `/api/experiments`, `/api/gaps` | Study results |
| `GET /api/reports`, `/api/reports/{name}` | Download tables |

The API reads saved results for the study pages. It does not rerun experiments. Uploaded flows are processed in memory and not saved.
