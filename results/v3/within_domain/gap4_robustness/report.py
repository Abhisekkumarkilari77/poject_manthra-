"""Generate the Gap 4 tables, figures and standalone notebook section."""
from run_all import ROOT,OUT,T,np,pd
from run_within_preflight_and_g1_to_g3 import holm_adjust
from scipy.stats import wilcoxon
import matplotlib.pyplot as plt
import base64,nbformat as nb
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output

def file(tag):
    return T/f'within_gap4_{tag}.csv'

def build():
    tables={}
    def save(tag,df):
        df.to_csv(file(tag),index=False)
        tables[tag]=df
    for tag in ['dataset_inventory','condition_results','defense_comparison','data_quality_checks']:
        tables[tag]=pd.read_csv(file(tag))
    a=tables['condition_results']
    b=tables['defense_comparison']
    keys=['dataset','seed']
    assert len(a)==72 and not a.duplicated(keys+['condition']).any()
    assert len(b)==1152 and not b.duplicated(keys+['condition','method','target']).any()
    clean=a[a.condition=='R0'].copy()
    old=pd.read_csv(ROOT/'results/v3/gap1/tables/gap1_within_results.csv').rename(columns={'experiment':'dataset'})
    for metric in ['accuracy','macro_f1','attack_recall','fpr']:
        clean[metric+'_delta']=clean[metric].values-old.set_index(keys)[metric].reindex(clean.set_index(keys).index).values
    print(clean.filter(like='_delta').abs().max())
    save('clean_baseline',clean)
    def summary(frame,groups,metrics):
        d=frame.groupby(groups)[metrics].agg(['mean','std'])
        d.columns=['_'.join(c) for c in d.columns]
        return d.reset_index()
    save('condition_summary',summary(a,['dataset','condition'],list(a.columns[3:])))
    save('method_summary',summary(b,['dataset','condition','method','target'],list(b.columns[5:])))
    save('risk_coverage',b[b.target<1])
    deg=a[keys+['condition','prediction_change','gate_change']].copy()
    for metric in ['accuracy','macro_f1','coverage','selective_risk']:
        diff=clean.set_index(keys)[metric].reindex(a.set_index(keys).index).values-a[metric]
        deg[metric+('_increase' if metric=='selective_risk' else '_drop')]=-diff if metric=='selective_risk' else diff
    save('degradation',deg)
    rng=np.random.default_rng(404)
    ci=[]
    for (ds,c),part in deg.groupby(['dataset','condition']):
        for m in deg.columns[3:]:
            vals=part[m].dropna().values
            if len(vals):
                low,high=np.quantile(rng.choice(vals,(10000,len(vals))).mean(axis=1),[.025,.975])
                ci.append(dict(dataset=ds,condition=c,metric=m,mean=vals.mean(),lower=low,upper=high))
    save('confidence_intervals',pd.DataFrame(ci))
    tests=[]
    effects=[]
    for cov in [.7,.8,.9]:
        risk=b[(b.target==cov)&(b.condition!='R0')].groupby(['dataset','method']).selective_risk.mean().unstack()
        for method in risk.columns.drop('QACS'):
            delta=(risk[method]-risk.QACS).round(12)
            for ds,x in delta.items():
                effects.append(dict(dataset=ds,target=cov,reference=method,risk_reduction_pp=100*x))
            w,p=wilcoxon(delta,alternative='greater') if delta.any() else (0,1)
            tests.append(dict(target=cov,reference=method,n=len(delta),mean_reduction_pp=100*delta.mean(),wins=(delta>0).sum(),W=w,p=p))
    tests=pd.DataFrame(tests)
    tests['p_holm']=holm_adjust(tests.p.to_numpy())
    save('statistical_tests',tests)
    save('effect_sizes',pd.DataFrame(effects))
    pictures=[]
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.prop_cycle':plt.cycler(color=['#145a87','#dc6929','#008676','#873770','#627493'])})
    def plot(title,label,frame=None):
        fig,ax=plt.subplots(figsize=(8.4,3.8),layout='constrained')
        ax.set_title(f'4.{len(pictures)+1}   {title}',loc='left',weight='bold')
        ax.set_ylabel(label)
        if frame is not None:
            frame.plot(ax=ax,marker='o',linewidth=2,rot=0)
            ax.grid(axis='y',alpha=.22)
            ax.legend(fontsize=8,ncol=3)
        return fig,ax
    def finish(fig):
        path=OUT/'figures'/f'within_gap4_{len(pictures)+1:02d}'
        for ext in ['png','pdf']:
            fig.savefig(path.with_suffix('.'+ext),dpi=210)
        pictures.append(base64.b64encode(path.with_suffix('.png').read_bytes()).decode())
        plt.close(fig)
    display_data=a.copy()
    display_data.dataset=display_data.dataset.str.replace('WITHIN_','')
    for col,title in [('accuracy','Accuracy'),('macro_f1','Macro-F1'),('attack_recall','Attack recall'),('fpr','False positive rate'),('prediction_change','Prediction disagreement')]:
        frame=display_data.pivot_table(index='condition',columns='dataset',values=col).iloc[:4]*100
        frame.index=pd.Index([0,1,5,10],name='Maximum duration error (%)')
        fig,ax=plot(title+' under duration noise',title+' (%)',frame)
        finish(fig)
    sub=b[(b.condition!='R0')&(b.target<1)]
    frame=sub.pivot_table(index='target',columns='method',values='selective_risk')*100
    frame.index=pd.Index([70,80,90],name='Target coverage (%)')
    fig,ax=plot('Risk at matched coverage across recording errors','Selective risk (%)',frame)
    ax.set_xticks([70,80,90])
    finish(fig)
    mat=deg.pivot_table(index='dataset',columns='condition',values='macro_f1_drop')*100
    fig,ax=plot('Macro-F1 loss from clean data','')
    im=ax.imshow(mat,aspect='auto',cmap='RdBu_r',vmin=-abs(mat.values).max(),vmax=abs(mat.values).max())
    ax.set_xticks(range(8),mat.columns)
    ax.set_yticks(range(3),mat.index.str.replace('WITHIN_',''))
    for (i,j),val in np.ndenumerate(mat.values):
        ax.text(j,i,f'{val:.2f}',ha='center',va='center',color='white' if abs(val)>.6*abs(mat.values).max() else 'black')
    fig.colorbar(im,label='Percentage points')
    finish(fig)
    fig,ax=plot('Selective risk at 80% coverage','Risk (%)')
    (sub[sub.target==.8].pivot_table(index='dataset',columns='method',values='selective_risk')*100).plot.bar(ax=ax,rot=0)
    ax.legend(fontsize=8,ncol=3)
    finish(fig)
    fig,ax=plot('Inspection workload at the frozen threshold','Inspected (%)',display_data.pivot_table(index='condition',columns='dataset',values='inspection_rate')*100)
    finish(fig)
    fig,ax=plot('Macro-F1 loss with 95% seed bootstrap intervals','Percentage points')
    for i,(ds,g) in enumerate(tables['confidence_intervals'].query("metric=='macro_f1_drop'").groupby('dataset')):
        ax.errorbar(np.arange(8)+(i-1)*.18,g['mean']*100,yerr=np.maximum(0,np.array([g['mean']-g.lower,g.upper-g['mean']])*100),fmt='o',capsize=3,label=ds[7:])
    ax.set_xticks(range(8),mat.columns)
    ax.legend()
    finish(fig)
    notebook(tables,pictures)

def notebook(tables,pictures):
    path=ROOT/'notebooks/QACS_IDS_Same_Domain.ipynb'
    n=nb.read(path,4)
    start=next(i for i,c in enumerate(n.cells) if c.source.startswith('## Gap 4'))
    end=next(i for i,c in enumerate(n.cells) if c.source.startswith('## Gap 5'))
    cells=[]
    def md(t): cells.append(nb.v4.new_markdown_cell(t))
    def code(t): cells.append(nb.v4.new_code_cell(t))
    def show(*names):
        code('\n'.join(f'table(g4["{name}"])' for name in names))
    def charts(i,j):
        code(f'for chart in charts4[{i}:{j}]:\n    display(Image(data=base64.b64decode(chart), width=820))')
    a=tables['condition_results']
    inv=tables['dataset_inventory']
    tables['split_audit']=pd.read_csv(file('split_audit'))
    tables['gap1_replay']=pd.read_csv(file('gap1_replay'))
    assert tables['gap1_replay'].max_abs_error.max()<1e-10
    means=a.groupby('condition').mean(numeric_only=True)
    ci=tables['confidence_intervals']
    clean=tables['clean_baseline']
    delta=clean.filter(like='_delta').abs().to_numpy().max()
    tests=tables['statistical_tests']
    worst=means.macro_f1.idxmin()
    fallback=tables['data_quality_checks'].query("condition=='R0' and logistic_fallback").dataset.tolist()
    summary=f"""Across the nine runs, mean macro-F1 was **{means.macro_f1.R0:.4f}** on clean data and **{means.macro_f1.R3:.4f}** at 10% duration noise. The lowest mean was **{means.macro_f1.min():.4f}** under {worst}. At 10% noise, {means.prediction_change.R3:.2%} of predictions and {means.gate_change.R3:.2%} of inspection decisions changed. These averages give equal weight to each run."""
    print(summary,delta,fallback)
    md(f"""## Gap 4 · Same-domain measurement robustness

{summary}

### 4.1 Objective
Measure how recording errors affect classification, inspection decisions and risk among accepted flows.

### 4.2 Hypothesis
At equal coverage, does QACS reduce selective risk relative to other ranking methods? This supplementary analysis addresses data quality. It does not measure adversarial robustness.

### 4.3 Experimental configuration
Nine frozen forests cover three datasets and three seeds. Each of eight conditions uses the full holdout for that run, giving **{inv.test_rows.sum():,} flow evaluations per condition** and **{8*inv.test_rows.sum():,} overall**. Repeated observations are included. The 200-flow samples in Gaps 5 and 6 are separate.

### 4.4 Dataset and model verification
All nine forest hashes matched the manifest. Model directory hashes were unchanged after evaluation. The first table includes historical leakage flags. The second independently counts distinct six-feature combinations shared between partitions. UNSW uses a separate test file with overlapping measurements. Such matches do not establish flow identity.""")
    source="g4 = {}\n"
    for name,df in tables.items():
        source+=f'g4["{name}"] = pd.read_csv(StringIO({df.to_csv(index=False)!r}))\n'
    code(source+'charts4 = '+repr(pictures))
    cells[-1].metadata.jupyter={'source_hidden':True}
    show('dataset_inventory','split_audit')
    md(f"""### 4.5 Clean baseline
The first table replays the archived Gap 1 models on their original final-validation partitions. All nine runs reproduced accuracy, macro-F1, attack recall and false-positive rate within 1e-10.

The second table gives the R0 reference for this study. Gaps 2-4 use E1 for CIC and E3 for UNSW, whereas Gap 1 used E2 and E4. CIC thresholds differ. UNSW here uses the separate 82,332-row test file instead of the smaller source holdout. TON uses E5 in both cases, with small numeric differences between the fast scoring path and the saved preprocessing pipeline. Compare R1-R7 only against R0, never against the archived scores.

Delta columns subtract the archived Gap 1 measurements. The maximum absolute difference across accuracy, macro-F1, recall and false-positive rate was {delta:.7g}. Coverage and selective risk use the frozen gate here. Average precision summarizes the precision-recall curve.""")
    show('gap1_replay','clean_baseline')
    md("""### 4.6 Recording conditions
| ID | Change to recorded fields |
|---|---|
| R0 | Original values |
| R1–R3 | Duration multiplied by one plus a uniform offset bounded by ±1%, ±5% or ±10%, using the same draws across levels |
| R4 | Randomly remove 5% of durations and apply the frozen training imputer |
| R5 | Round packet rate to two decimal places |
| R6 | Round duration to the nearest millisecond |
| R7 | Apply 5% duration noise, both rounding rules and the R4 missingness mask |

Only the specified fields change. Derived fields remain as recorded. The quality table counts missing cells before imputation and rows changed relative to clean data.""")
    show('data_quality_checks')
    md('### 4.7 Dataset means and sample standard deviations')
    show('condition_summary')
    charts(0,4)
    md('### 4.8 Measurements for every seed')
    show('condition_results')
    md('### 4.9 Degradation\nDrops subtract each condition from clean performance. Risk increase reverses that subtraction. Change rates count disagreements with the same clean rows.')
    show('degradation')
    charts(4,5)
    md("""### 4.10 Defensive method comparison
RF evaluates all rows. Five selective methods accept the lowest scores at each target coverage, breaking ties in original row order. The logistic model learns to predict errors on the validation partition only. A single validation class triggers a QACS fallback. Runs with fallback count as repeated QACS scores, not independent logistic evidence.

Accepted recall and false-positive rate use accepted positives and accepted negatives respectively. A dash marks an undefined value. Confidence and binary entropy often induce identical rankings.""")
    show('method_summary')
    md('### 4.11 Risk and coverage\nThe next table includes all seed-level comparisons. AURC integrates the full ranked curve and repeats across coverage targets. Figures 4.6 and 4.8 average R1–R7. Figure 4.9 uses the frozen gate.')
    show('defense_comparison')
    charts(5,9)
    md("""### 4.12 Statistical tests
Each dataset contributes one paired difference after averaging seeds and R1–R7. Positive percentage points favor QACS. One-sided Wilcoxon signed-rank tests use Holm correction across 12 comparisons. With three datasets, even three positive nonzero differences give a minimum exact one-sided p-value of 0.125. These tests cannot establish significance at 0.05.""")
    show('statistical_tests','effect_sizes')
    md('### 4.13 Confidence intervals\nPercentile intervals use 10,000 bootstrap resamples of the three paired seed measurements within each dataset. These descriptive bounds capture limited seed variation and cannot quantify generalization to new datasets.')
    charts(9,10)
    show('confidence_intervals')
    md(f"""### 4.14 Reading the figures
Figures 4.1–4.5 isolate duration noise. Figure 4.7 includes all conditions. Positive losses indicate worse performance. Overlapping lines can hide methods with identical ranks.

### 4.15 Key findings
{summary}

### 4.16 Limitations
UNSW shares feature combinations across files. Seed repetitions share observations. Uniform recording noise models only one error distribution. Logistic fallback occurred in {len(fallback)} of nine runs. Earlier sampled results are retained below for comparison.

### 4.17 Conclusion
At 80% coverage across R1-R7, QACS selective risk exceeded confidence ranking by 2.53 percentage points and logistic fusion by 2.79 points. It was 0.83 points lower than distance alone. No comparison established a statistically significant QACS advantage after correction.

#### Earlier 200-flow pilot per seed
This smaller sample is separate from the full-holdout analysis.""")
    code('table(sensor_noise)')
    n.cells[start:end]=cells
    n.cells[0].source=n.cells[0].source.replace('The tables and figure are embedded.', 'Tables and figures are embedded. Gap 4 documents differences in holdout selection between sections.')
    n.cells[-2].source='## Split and leakage checks\n\n'+'All nine runs passed the archived checks. See section 4.4 for the additional feature overlap audit on UNSW.'
    shell=InteractiveShell.instance()
    count=0
    for c in n.cells:
        if c.cell_type!='code': continue
        count+=1
        c.execution_count=count
        with capture_output() as out:
            result=shell.run_cell(c.source)
        result.raise_error()
        c.outputs=[nb.v4.new_output('display_data',data=o.data,metadata=o.metadata) for o in out.outputs]
    nb.validate(n)
    assert sum('image/png' in o.data for c in cells for o in c.get('outputs',[]))==10
    nb.write(n,path)
    folder=OUT/'reports'
    folder.mkdir(exist_ok=True)
    report='\n\n'.join(c.source for c in cells if c.cell_type=='markdown')
    def markdown(df):
        rows=[df.columns,['---']*len(df.columns),*df.astype(str).values]
        return '\n'.join('| '+' | '.join(row)+' |' for row in rows)
    report+='\n\n## Condition means\n\n'+markdown(means.drop(columns='seed').round(5).reset_index())
    report+='\n\n## Gap 1 reproduction\n\n'+markdown(tables['gap1_replay'].round(6))
    report+='\n\n## Shared feature combinations\n\n'+markdown(tables['split_audit'])
    report+='\n\n## Paired comparisons\n\n'+markdown(tests.round(5))
    report+='\n\n'+'\n\n'.join(f'![Figure 4.{i}](../figures/within_gap4_{i:02d}.png)' for i in range(1,11))
    (folder/'SAME_DOMAIN_GAP4_REPORT.md').write_text(report,encoding='utf8')
    print(count,'executed cells')
if __name__=='__main__':
    build()
