# QACS-IDS — Viva Q&A, Reproducibility Guide & Final Deliverables

## 1. Key Viva Questions & Verified Answers

**Q1: Why is QACS-IDS called "lightweight"?**  
On `E1` seed `11` (`2,000` flows), the complete QACS-IDS pipeline has a `49.44 MB` serialized footprint, trains `40,000` flows in `5.09 s`, classifies at `0.0296 ms/flow` (`33,774.1` flows/s) with `455.2 MB` peak RAM, and cuts SHAP compute time by `82.18%` mean across all `18` runs via risk-triggered explanation.

**Q2: Why did you only use 6 flow features instead of all 80+ dataset columns?**  
Cross-benchmark transfer requires **semantic feature compatibility (Gap 8)**. Only `6` duration/packet-count features (`F6`) and `5` derived transforms (`F11`) align cleanly across `CIC-IDS2017`, `UNSW-NB15`, and `ToN-IoT`. Directional byte counters and `CIC` `Protocol` were excluded after alignment audits failed to verify identical measurement layers.

**Q3: Why did `H2` and `H3` remain "not supported" scientifically?**  
With `n = 6` directed cross-benchmark pairs, exact one-sided Wilcoxon tests have a minimum raw p-value of `1/64 = 0.015625`, which cannot clear multi-test Holm thresholds (`0.00417` / `0.00833`), and the physical rule score `V` was constant (`0`) on all eligible target rows. Rather than tuning on target labels, we report these negative statistical results honestly and show that `protect0.5` (`λ = 0.50`) still preserves `12.21%` automatic attack recall at `80%` coverage.

**Q4: Why did LODO improve `CIC` recall (`57.26%`) but not `UNSW` (`0.17%`) or `ToN-IoT` (`2.68%`)?**  
Combining `UNSW + ToN` broadens attack feature coverage for `CIC` at the cost of higher FPR (`47.86%`), whereas `UNSW` and `ToN-IoT` attack distributions remain separated from `CIC` in the 6-feature packet/duration subspace.

**Q5: Why did `0` invalid perturbations appear in Gap 4 (`43,200` rows)?**  
Gap 4 clips black-box perturbations to valid source-training bounds, so `100%` of generated perturbations remained physically valid. Invalid-input rejection is verified separately on unmodified `CIC` targets (`E3 7/7`, `E5 8/8`) and fixed software boundary tests (`18/18` runs passing `3/3` critical violations).

---

## 2. Reproducibility Guide

```powershell
# 1. Verify all unit and integration tests
python -B -m unittest discover -s results/v6/tests -v
python -B -m unittest discover -s results/v4/boundaries/tests -v
python -B -m unittest discover -s results/v5/tests -v
python -B -m pytest -q -p no:cacheprovider

# 2. Run Streamlit demonstration dashboard (install streamlit first if needed)
pip install streamlit
streamlit run results/v6/demo/streamlit_app.py
```

---

## 3. Final Deliverables Checklist

| Deliverable | Status | Path |
|---|---|---|
| Complete Python source code | ✅ Complete | `src/`, `scripts/`, `results/v5/`, `results/v6/` |
| Final README | ✅ Complete | [`README.md`](file:///d:/final_year_sample/README.md) |
| Jupyter Notebook (24-section) | ✅ Complete | [`QACS_IDS_Colab_and_Jupyter.ipynb`](file:///d:/final_year_sample/notebooks/QACS_IDS_Colab_and_Jupyter.ipynb) |
| Trained models (`18` RF + `9` LODO) | ✅ Complete | `models/`, `results/runs/` |
| Experimental results (`V3`–`V6`) | ✅ Complete | `results/v6/` |
| Independent audit & benchmark | ✅ Complete | [`FINAL_PROJECT_AUDIT.md`](file:///d:/final_year_sample/results/v6/final/FINAL_PROJECT_AUDIT.md) |
| IEEE research paper manuscript | ✅ Complete | [`IEEE_PAPER_MANUSCRIPT.md`](file:///d:/final_year_sample/results/v6/final/IEEE_PAPER_MANUSCRIPT.md) |
| Streamlit dashboard | ✅ Complete | [`streamlit_app.py`](file:///d:/final_year_sample/results/v6/demo/streamlit_app.py) |
| Viva Q&A & reproducibility guide | ✅ Complete | [`VIVA_QA_AND_DELIVERABLES.md`](file:///d:/final_year_sample/results/v6/final/VIVA_QA_AND_DELIVERABLES.md) |
| Presentation PPT | ✅ Existing | [`QACS_IDS_Review_V4.pptx`](file:///d:/final_year_sample/results/v4/reassessment/publication/QACS_IDS_Review_V4.pptx) |
