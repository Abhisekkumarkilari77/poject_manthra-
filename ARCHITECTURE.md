# Architecture of the two-dataset system

```mermaid
flowchart LR
  A[CIC-IDS2017 adapter] --> C[Shared flow table]
  B[UNSW-NB15 adapter] --> C
  C --> D[13 shared features]
  D --> E[Train on one dataset]
  E --> F[Lock models]
  F --> G[Transfer, robustness, drift, SHAP]
  G --> H[Tables and report]
  F --> I[API]
  H --> I
  I --> J[Dashboard]
```

| Part | File |
|---|---|
| Dataset adapters, cleaning, splits | `src/xids/data.py` |
| Shared features and valid flow changes | `src/xids/features.py` |
| Baselines, joint network, calibration, metrics | `src/xids/models.py` |
| Drift measures and ADWIN | `src/xids/drift.py` |
| SHAP values and similarity | `src/xids/explain.py` |
| Risk signals, fusion and abstention | `src/xids/risk.py` |
| API | `src/xids/api.py` |
| Dashboard | `src/xids/dashboard.html` |
| Study settings | `configs/xids.yaml`, `configs/xids_gaps.yaml` |
| Experiment stages | `scripts/run_xids.py`, `scripts/run_xids_analysis.py`, `scripts/run_xids_ablation.py`, `scripts/run_xids_gaps.py` |
| Tables, figures, report | `scripts/summarize_xids.py`, `scripts/report_xids.py`, `scripts/gaps_xids.py` |
| Tests | `tests/xids` |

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
