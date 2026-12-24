# Implementation progress

All 15 phases were run on 24 December 2026. A complete phase means the software and experiment are done. It does not mean the research goal was reached. The [scientific report](FINAL_SCIENTIFIC_REPORT.md) gives the findings.

| Phase | Status | Files and evidence | Command | Open point |
|---|---|---|---|---|
| 1. Repository assessment | complete | PROJECT_REFACTORING_PLAN.md | `git stash create; file survey` | Restore point covers tracked files only |
| 2. Two-dataset integration | complete | src/xids/data.py; results/xids/data | `run_xids.py build --dataset cic|unsw` | CIC label errors remain |
| 3. Common features | complete | COMMON_FEATURE_CONTRACT.json; src/xids/features.py | `summarize_xids.py` | Extraction from packets blocked: captures missing |
| 4. Baselines | complete | src/xids/models.py; results/xids/models | `run_xids.py train; run_xids.py lock` | Two settings tried per algorithm |
| 5. Cross-dataset evaluation | complete | results/xids/evaluation_*.csv | `run_xids.py evaluate` | CIC to UNSW fails |
| 6. Generalization model | complete, goal not reached | results/xids/gains_*.csv | `run_xids.py train; run_xids.py evaluate` | No consistent gain over logistic regression |
| 7. Black-box robustness | complete | results/xids/adversarial_*.csv | `run_xids_analysis.py adversarial` | Flow records only, random search |
| 8. Concept drift | complete | results/xids/drift_*.csv | `run_xids_analysis.py drift` | UNSW shows little drift |
| 9. Explanations | complete | results/xids/explanation_*.csv | `run_xids_analysis.py explain` | 200 flows per run |
| 10. Joint optimization | complete, partly effective | results/xids/ablation_*.csv | `run_xids_ablation.py` | Costs clean macro-F1 |
| 11. Backend and API | complete | src/xids/api.py | `python -m src.xids.api` | No login; local use only |
| 12. Dashboard | complete | src/xids/dashboard.html | `python -m src.xids.api, checked in a browser` | None |
| 13. Full evaluation | complete | RESEARCH_RESULTS.csv; results/xids/summary | `summarize_xids.py` | Three seeds |
| 14. Testing | complete | TEST_RESULTS.json; tests/xids | `pytest` | Seven older archived tests still fail; no automated browser test |
| 15. Documentation and paper | draft | FINAL_SCIENTIFIC_REPORT.md; docs/PAPER_DRAFT_TWO_DATASETS.md | `report_xids.py` | Venue, authors, template and some references are open |

## Extension to eleven gaps

The plan was later extended to G1 to G11. Results are in [RESEARCH_GAPS.md](RESEARCH_GAPS.md).

| Added part | Files | Command |
|---|---|---|
| Risk fusion and abstention (G2, G3) | `src/xids/risk.py` | `run_xids_gaps.py fit`, `lock`, `evaluate` |
| Sensor errors (G4) | `src/xids/features.py` | `run_xids_gaps.py evaluate` |
| Explanation cost (G6) | `scripts/run_xids_gaps.py` | `run_xids_gaps.py cost` |
| Provenance (G7) | `results/xids/gaps/provenance.json` | `run_xids_gaps.py provenance` |

The cost test was interrupted after 15 of 24 runs. It continued from its log without repeating any run.

## Problems found and fixed

- The first robustness test expected high accuracy on a label that the robustness loss is designed to blur. The test now checks the plain loss.
- The installed `starlette` test client does not accept the installed `httpx`. The tests call the application directly.
- The dashboard gave no sign that a first explanation was being calculated. It now does.

## Changed existing files

`README.md`, `requirements.txt` and `.gitignore`. XGBoost and LightGBM were installed. The cleaned flow tables are not tracked by Git and can be rebuilt with the `build` stage. The first study was committed as `5c5199d`.
