# Cross-domain V8
The HTML and executed notebook are in notebooks/QACS_IDS_Cross_Domain_V8.*. The reports directory explains scope and limitations. Run from the repository root with the existing project Python environment and V4/V5 caches, V6 evidence and trusted V7 model bundles. Python dependencies include NumPy, pandas, SciPy, sklearn, SHAP, joblib, PyYAML, Matplotlib, IPython, nbformat and nbconvert. The vendor path supplies locally installed boosting libraries only.

Run these in order to regenerate V8. The commands overwrite V8 artifacts. Review the written interpretations against any new results.

    python -B results/v8/scripts/batch.py train diagnose selection risk qualitycheck explain ers
    python -B results/v8/scripts/summary.py
    python -B results/v8/scripts/release.py
    python -B results/v8/tests/test_release.py

The parts directory contains per-seed copies merged into the analysis CSVs. Do not count those twice. Models are keyed by the source digest prefix and seed. V7 selected indices and medians are reused. All study comparisons are exploratory.
