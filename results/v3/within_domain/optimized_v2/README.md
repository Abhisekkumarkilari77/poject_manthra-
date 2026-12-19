# Same-domain model evaluation

Use the original Python 3.11 project environment plus the packages in requirements-extra.txt. The local vendor directory already contains these packages. Run python -B run_all.py from this directory to resume. The pipeline reads the archived data and the previous within-domain baseline, then writes isolated models and measurements here and the optimized notebook and HTML under notebooks.

The files ending in _final.joblib are the full models with the validation constraints applied. The files ending in _scores.csv are exploratory, before enforcing those constraints. Use tables/outcomes.csv for final evaluation. For feature order, categorical levels, and imputation use configs and scripts/data.py. String-coded byte fields are frequency encoded. The first six columns use the original harmonization. Records with unknown categorical values use code -1.

The six shared measurements are checked against the cache along with the labels before fitting. The UNSW official test file is reused. Its feature overlap with training is documented in the original split audit. The other two datasets use grouped splits. The benchmark has already been examined and needs independent confirmation. Do not interpret high aggregate accuracy as a false-positive guarantee.

The training stage saves Optuna journals and resumes missing trials. Remove no existing data when reproducing. For a fresh study use a separate output directory with a copy of these scripts under the same parent. The notebook displays embedded measurements and figures. Rebuilding the figures requires running scripts/report.py after scripts/stats.py.
