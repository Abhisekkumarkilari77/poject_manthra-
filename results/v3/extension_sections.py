"""Notebook text and checks for the V3 six-direction extension."""
from update_extension_notebook import START

G5 = """## 13. Gap 5 — SHAP reliability across six directions

Each of the 18 frozen forests uses one 200-row source training background for all four conditions. The three control conditions each contribute 200 pairs per run. The fourth condition uses all 2,400 fixed observations for the same 200 original target flows. The 54,000 comparisons include 18,000 previously verified E1 and E3 pairs.

The noise control uses 5% relative variation. The primary H5 contrast subtracts archived cosine similarity from small-noise similarity. Positive differences indicate less stable explanations under the archived condition. First average the 12 repeats within each flow and seed, then average available seeds per flow. The sensitivity analysis gives equal weight to each clean feature group.

Each analysis applies Holm correction across six two-sided paired Wilcoxon tests. The 95% intervals use 5,000 bootstrap resamples. Results describe the observed cohorts. Repeated flows and seeds do not provide independent network sites.
"""
CODE5 = (
    """# 13.1 Matched explanation reliability
"""
    + START
    + """g5 = root / 'results/v3/gap5_ext'
cells = pd.read_csv(g5 / 'phase3/shap_reliability_6dir.csv')
means = pd.read_csv(g5 / 'phase3/shap_reliability_summary_6dir.csv')
h5 = pd.read_csv(g5 / 'phase4/h5_6dir_statistical_results.csv')
lineage = pd.read_csv(g5 / 'manifests/pair_lineage.csv')
assert len(cells) == 72 and cells.n_pairs.sum() == 54000 and len(means) == 24
assert len(lineage) == 18 and lineage.max_bg.eq(200).all()
assert h5.groupby('unit').size().to_dict() == {'feature_group': 6, 'flow': 6}
display(Markdown('### Mean reliability by direction and condition'))
with pd.option_context('display.max_columns', None):
    display(means.round(5))
display(Markdown('### H5 paired results by flow and feature group'))
cols = ['experiment', 'unit', 'n_units', 'mean_degradation', 'ci95_low', 'ci95_high', 'p_raw', 'p_holm', 'degraded']
display(h5[cols].style.format({'p_raw':'{:.4g}', 'p_holm':'{:.4g}', 'mean_degradation':'{:.4f}', 'ci95_low':'{:.4f}', 'ci95_high':'{:.4f}'}).hide(axis='index'))
display(Image(filename=str(g5 / 'figures/shap_reliability_6dir.png')))
gap = lineage.max_rf_rounding_gap.max()
display(Markdown(f'**Numerical limitation.** SHAP stores split thresholds in single precision. Across the 12 new runs, the largest absolute difference between a rounded-tree probability and the original forest probability was {gap:.4f}. The largest attribution difference on the {int(lineage.checked.sum())} native RFShap spot checks was {lineage.max_abs_difference.max():.2g}. The stability measures describe SHAP explanations. Detector decisions use the original models.'))
"""
)

OVERVIEW = """## 8. V3 evaluation overview across all eight gaps

All eight evaluations cover E1 through E6 across CIC-IDS2017, UNSW-NB15 and the recovered ToN-IoT network data. E1 and E2 use CIC as the source, E3 and E4 use UNSW, and E5 and E6 use ToN-IoT. Three seeds per direction give 18 runs. The transfer directions reuse benchmarks. Independent confirmation remains pending.

The table distinguishes coverage from scientific support. The original V3 transfer analysis used a directional test. The later V4 reassessment reported a two-sided p-value of 0.0625 for the same decline. The six-direction H4 and H5 analyses below extend the original two-direction cohorts.
"""
CODE8 = (
    """# 8.1 Master overview and archive audit
"""
    + START
    + """import json
v3 = root / 'results/v3'
audit = json.loads((v3 / 'gap4_ext/phase2/integrity_audit_6dir.json').read_text())
checks = json.loads((v3 / 'gap5_ext/manifests/protected_files_verification.json').read_text())
h4 = pd.read_csv(v3 / 'gap4_ext/phase5/h4_6dir_statistical_results.csv')
h5 = pd.read_csv(v3 / 'gap5_ext/phase4/h5_6dir_statistical_results.csv')
pairs = pd.read_csv(v3 / 'gap5_ext/phase3/shap_reliability_6dir.csv')
assert audit['passed'] and checks['all_unchanged'] and checks['protected_file_count'] == 164
assert len(h4) == 42 and len(h5) == 12 and len(pairs) == 72 and pairs.n_pairs.sum() == 54000
assert set(h4.experiment) == set(h5.experiment) == set(pairs.experiment) == {f'E{i}' for i in range(1,7)}
both = int(h5.groupby('experiment').degraded.all().sum())
items = [
    ('1 · Transfer', '18 runs', 'Macro-F1 fell 29.75 points. V3 one-sided p = 0.03125, V4 two-sided p = 0.0625.'),
    ('2 · Risk fusion', '18 runs', 'No V3 advantage after correction across 28 comparisons.'),
    ('3 · Selective prediction', '18 runs and E3 follow-up', 'Inconclusive. Referral can remove correct detections.'),
    ('4 · Robustness', '216 configurations, 43,200 rows', f'{int(h4.significant_holm_0_05.sum())}/42 adjusted contrasts below 0.05. Inspection benefits vary by direction.'),
    ('5 · Explanation reliability', '72 cells, 54,000 pairs', f'{both}/6 directions show lower cosine stability in both paired analyses.'),
    ('6 · Explanation cost', '18 runs, 3,600 flows', 'Mean SHAP time saving of 82.18% in the original timing study.'),
    ('7 · Leakage checks', '18 frozen runs', 'No recorded leakage violations. All 164 protected files match.'),
    ('8 · Feature compatibility', '6 common features', 'The shared representation uses three primitive measurements and three derived values.'),
]
overview = pd.DataFrame(items, columns=['Research gap', 'Evidence', 'Interpretation'])
overview.insert(1, 'Directions', '6/6')
display(overview.style.hide(axis='index').set_properties(**{'text-align':'left', 'white-space':'normal'}))
display(Markdown('### Recovered ToN-IoT network archive'))
display(pd.read_csv(v3 / 'gap1/audit/archive_integrity.csv'))
"""
)
