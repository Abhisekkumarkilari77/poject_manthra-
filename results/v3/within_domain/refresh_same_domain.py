"""Refresh the separate same-domain report with embedded measurements."""
from pathlib import Path
import nbformat as nb
import pandas as pd
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output

here = Path(__file__).resolve().parent
path = here.parents[2]/'notebooks/QACS_IDS_Same_Domain.ipynb'
report = nb.read(path,4)
checks = report.cells[-2:]
gap4_start = next(i for i,c in enumerate(report.cells) if c.source.startswith('## Gap 4'))
gap5_start = next(i for i,c in enumerate(report.cells) if c.source.startswith('## Gap 5'))
full_gap4 = report.cells[gap4_start:gap5_start] if '4.17' in ''.join(c.source for c in report.cells[gap4_start:gap5_start] if c.cell_type=='markdown') else []
report.cells = report.cells[:next(i for i,c in enumerate(report.cells) if c.source.startswith('## Gap 4'))]
setup = report.cells[1]
setup.source = setup.source.split('# Same-domain measurements')[0]
setup.source = '\n'.join(line for line in setup.source.splitlines() if not line.startswith('clean = '))
setup.source += '\n# Same-domain measurements\n'
for name in ['sensor_noise','shap_noise','explanation_cost']:
    data = pd.read_csv(here/f'tables/within_{name}.csv')
    key = 'strategy' if name=='explanation_cost' else 'jitter_pct'
    assert len(data)==36 and data.n.eq(200).all()
    assert not data.duplicated(['dataset','seed',key]).any()
    assert set(data.dataset)=={'WITHIN_CIC','WITHIN_UNSW','WITHIN_TON'}
    assert set(data.seed)=={11,22,42} and data[key].nunique()==4
    print(data.groupby(key).mean(numeric_only=True).to_string())
    setup.source += f'{name} = pd.read_csv(StringIO({data.to_csv(index=False)!r}))\n'

def md(text):
    report.cells.append(nb.v4.new_markdown_cell(text))
def code(text):
    report.cells.append(nb.v4.new_code_cell(text))

md("""## Gap 4 · Detection under measurement noise

This supplementary robustness check measures sensitivity to errors in recorded flow duration. Query-limited adversarial robustness remains unmeasured.

Each dataset and seed contributes 200 randomly sampled test flows. A seeded uniform offset changes duration by up to 1%, 5% or 10% in either direction. The same offsets scale across levels. All other recorded fields, including packet rate, stay fixed. This isolates a single field error. The 0% rows are the matched baseline for this sample.

**Label change** counts the fraction of predictions that differ from baseline. **Gate change** measures switches between automatic decisions and inspection. Each row below averages the three seeds.""")
code("""noise_metrics = ['accuracy','macro_f1','label_change','coverage','gate_change']
table(sensor_noise.groupby(['dataset','jitter_pct'], as_index=False)[noise_metrics].mean())
table(sensor_noise)""")
md("""## Gap 5 · SHAP reliability under duration noise

Each forest uses a fixed background of 50 training flows. We compare each explanation with its clean counterpart. Overlap measures the fraction of shared features among the top three or five. Cosine similarity compares direction and Spearman correlation compares rank. Consistency averages cosine similarity across five nearest neighbors.

The fidelity gap measures the extra absolute change in attack probability from masking the three highest-ranked features compared with masking three randomly chosen features. Positive degradation means the gap fell relative to the clean baseline.""")
code("""reliability = shap_noise.rename(columns={'overlap':'overlap3'})
metrics = ['overlap3','overlap5','cosine','spearman','consistency','fidelity_gap','degradation']
table(reliability.groupby(['dataset','jitter_pct'], as_index=False)[metrics].mean())
table(reliability)""")
md("""## Gap 6 · Explanation cost and fidelity

The four strategies process the same clean sample in randomized order. Always-on explains every flow. Event-triggered explains inspected flows. The frozen risk trigger also explains flows above the validation set's 80th risk percentile. The adaptive strategy uses the current sample's 80th percentile and includes invalid flows.

Savings compare each strategy with always-on in the same run. Negative values mean extra time. Latency includes inference and SHAP, excluding setup and fidelity scoring. Each strategy was timed once per run, so small differences may reflect system load. Inspection capture uses the original frozen gate. A dash indicates no eligible observations.""")
code("""cost = explanation_cost.copy()
keys = ['dataset','seed']
baseline = cost[cost.strategy == 'always_on'].set_index(keys)
for metric, output in [('shap_time_s','shap_saved_pct'), ('mean_latency_ms','latency_saved_pct')]:
    reference = baseline[metric].reindex(cost.set_index(keys).index).to_numpy()
    cost[output] = 100 * (1 - cost[metric] / reference)
cost.loc[cost.n_inspected == 0, 'inspection_capture'] = float('nan')
cost = cost.rename(columns={'pct_explained':'fraction_explained'})
summary = ['fraction_explained','inspection_capture','mean_latency_ms','shap_saved_pct',
           'latency_saved_pct','flagged_fidelity_gap']
table(cost.groupby('strategy', as_index=False)[summary].mean())
table(cost.groupby(['dataset','strategy'], as_index=False)[summary].mean())
table(cost.sort_values(keys + ['strategy']))""")
md("""### Paired results across the nine runs
The table counts runs meeting both 10% time-saving thresholds. The fidelity difference compares the inspected flows explained by each strategy with the always-on inspected set. When capture falls below one, those sets differ.""")
code("""cost['both_10pct'] = (cost.shap_saved_pct >= 10) & (cost.latency_saved_pct >= 10)
cost['absolute_difference'] = (cost.flagged_fidelity_gap -
    baseline.flagged_fidelity_gap.reindex(cost.set_index(keys).index).to_numpy()).abs()
table(cost.groupby('strategy', as_index=False).agg(
    runs=('seed','size'), both_10pct=('both_10pct','sum'),
    min_latency_saved_pct=('latency_saved_pct','min'),
    fidelity_pairs=('absolute_difference','count'),
    max_fidelity_difference=('absolute_difference','max')))""")
if full_gap4:
    report.cells[gap4_start:next(i for i,c in enumerate(report.cells) if c.source.startswith('## Gap 5'))] = full_gap4
if full_gap4:
    checks[0].source='## Split and leakage checks\n\nAll nine runs passed the archived checks. See section 4.4 for the additional feature overlap audit on UNSW.'
report.cells.extend(checks)
shell = InteractiveShell.instance()
count = 0
for cell in report.cells:
    if cell.cell_type!='code':
        continue
    count += 1
    cell.execution_count = count
    with capture_output() as out:
        result = shell.run_cell(cell.source)
    result.raise_error()
    cell.outputs = [nb.v4.new_output('display_data',data=o.data,metadata=o.metadata) for o in out.outputs]
    assert count==1 or cell.outputs or cell.source.startswith('g4 = {}')
nb.validate(report)
nb.write(report,path)
print('Validated',count,'executed cells')
