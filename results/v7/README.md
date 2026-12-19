# Cross-domain V7
Open notebooks/QACS_IDS_Cross_Domain_V7.html from the project root for the saved analysis. The notebook loads saved CSVs and PNGs by default. REBUILD runs the pipeline in order and overwrites the V7 results. The narratives describe this run and require review after a new experiment.

Run python -B results/v7/tests/test_release.py to check the release. Run python -B results/v7/scripts/publish.py to regenerate the two notebook artifacts from current results.

The project requires the existing V4 score archive, V5 split and matrix caches, V6 evidence and the archived model paths from the inventory. Training imports boosting packages from the existing optimized_v2/vendor dependency directory. No same-domain data or scores are used. Model files are keyed by source digest prefix and seed. The numbered SHAP CSVs are seed partitions of the merged tables. Do not sum both.

The scripts use Python 3.11, NumPy, pandas, SciPy, scikit-learn, joblib, XGBoost, LightGBM, CatBoost, SHAP, matplotlib, IPython, nbformat and nbconvert. Run from this workspace. Model files use joblib and should only be loaded from trusted sources.
