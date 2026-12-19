"""Render a self-contained report from the locked measurements."""
from data import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix,roc_curve,precision_recall_curve
from sklearn.calibration import calibration_curve
from scipy.stats import wilcoxon
import nbformat as nb,base64
from nbconvert import HTMLExporter
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
F=O/'figures'
colors=['#136980','#d2772a','#4c8966','#834977','#9e453f']
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.prop_cycle':plt.cycler(color=colors),'font.size':9})
ds=['cic','ton','unsw']
def load(k):return pd.read_csv(T/f'{k}.csv')
a=load('outcomes')
mat=load('target_matrix').set_index('condition')
summary=load('summary').set_index('dataset')
screen=load('screen')
trials=load('trials').query("state=='COMPLETE'")
assert len(trials)==270
tune=load('thresholds')
imp=load('importance')
risk=load('risk')
xai=load('xai')
cost=load('cost').groupby(['dataset','seed','strategy'],as_index=False).median(numeric_only=True)
cost['saving_pct']=100*(1-cost.shap_ms/cost.groupby(['dataset','seed']).shap_ms.transform(lambda s:s.loc[cost.loc[s.index,'strategy']=='always'].iloc[0]))
data={}
for d in ds:
    arrays=[np.load(O/f'manifests/{d}_{s}_final.npz') for s in [11,22,42]]
    data[d]=tuple(np.concatenate([r[k] if k=='y' else r['p'][0] if k=='p' else r['p'][0]>=r['threshold'] for r in arrays]) for k in ['y','p','pred'])
def axes(n=1):
    fig,axs=plt.subplots(1,n,figsize=(10,3.65),layout='constrained',squeeze=False)
    return fig,axs[0] if n>1 else axs[0,0]
def save(i,title,fig,ax=None,ylabel=''):
    fig.suptitle(f'{i:02d}   {title}',ha='left',x=.02,fontsize=13,fontweight='bold',color='#173b50')
    if ax is not None:
        ax.set_ylabel(ylabel)
        ax.grid(axis='y',alpha=.16)
        if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=8,frameon=False,ncol=3)
    fig.savefig(F/f'{i:02d}.png',dpi=145)
    plt.close(fig)
fig,ax=axes()
(summary[['old_accuracy','accuracy']]*100).rename(columns={'old_accuracy':'Original','accuracy':'Optimized'}).plot.bar(ax=ax,rot=0)
save(1,'Full-coverage accuracy across eight conditions',fig,ax,'Accuracy (%)')
fig,ax=axes()
(summary[['accuracy','balanced','recall','fpr']]*100).plot.bar(ax=ax,rot=0)
save(2,'Accuracy and error rates by dataset',fig,ax,'Percent')
fig,ax=axes()
image=ax.imshow(mat.T*100,cmap='RdYlGn',vmin=80,vmax=100,aspect='auto')
ax.set_xticks(range(8),mat.index)
ax.set_yticks(range(4),mat.columns)
for (i,j),v in np.ndenumerate(mat.T.values):
    ax.text(j,i,f'{100*v:.2f}',ha='center',va='center',color='white' if v>.955 or v<.84 else 'black')
fig.colorbar(image,label='Accuracy (%)')
save(3,'Condition averages over three seeds',fig)
fig,ax=axes()
for i,d in enumerate(ds):
    z=a[a.dataset==d]
    ax.scatter(np.tile(np.arange(8),3)+.13*(i-1),100*z.accuracy,label=d,alpha=.7)
ax.axhline(90,color='#ad3842',ls='--')
ax.set_xticks(range(8),mat.index)
save(4,'Every seed against the 90% target',fig,ax,'Accuracy (%)')
fig,axs=axes(3)
for ax,d in zip(axs,ds):
    y,p,h=data[d]
    cm=confusion_matrix(y,h)
    ax.imshow(cm,cmap='Blues')
    for (i,j),v in np.ndenumerate(cm):ax.text(j,i,f'{v:,}',ha='center',color='white' if v>cm.max()/2 else 'black')
    ax.set(xticks=[0,1],yticks=[0,1],xlabel='Predicted',ylabel='Actual',title=d.upper())
save(5,'Clean holdouts pooled across seeds · 0 benign, 1 attack',fig)
fig,ax=axes()
(screen.pivot_table(index='model',columns='dataset',values='accuracy').loc[['RF6','RF','ExtraTrees','XGBoost','LightGBM','CatBoost','HistGB','Voting','Stacking']]*100).plot.bar(ax=ax,rot=20)
save(6,'Development screening on validation samples',fig,ax,'Accuracy (%)')
fig,axs=axes(3)
for ax,d in zip(axs,ds):
    imp[imp.dataset==d].groupby('feature').mean_abs_shap.mean().nlargest(6).sort_values().plot.barh(ax=ax)
    ax.set(title=d.upper(),ylabel='',xlabel='Mean absolute SHAP')
    ax.tick_params(labelsize=7)
save(7,'Most influential clean-flow features · raw margin',fig)
fig,ax=axes()
for d in ds:
    z=trials[trials.dataset==d]
    ax.plot(np.stack([q.value.cummax() for _,q in z.groupby('seed')]).mean(axis=0),label=d)
save(8,'Best validation score by completed trial (zero indexed)',fig,ax,'Composite score')
fig,ax=axes()
tune.query("calibration=='raw'").pivot_table(index='threshold',columns='dataset',values='accuracy').plot(ax=ax)
save(9,'Uncalibrated threshold sweep on validation rows',fig,ax,'Accuracy')
for i in [10,11,12]:
    fig,ax=axes()
    for d,(y,p,h) in data.items():
        if i==10:
            b,l,_=precision_recall_curve(y,p)
        elif i==11:l,b,_=roc_curve(y,p)
        else:b,l=calibration_curve(y,p,n_bins=12,strategy='quantile')
        ax.plot(l,b,label=d,marker='o' if i==12 else None)
    if i!=10:ax.plot([0,1],[0,1],ls=':',color='#999999')
    ax.set_xlabel(['Recall','False-positive rate','Predicted probability'][i-10])
    save(i,['Precision and recall','ROC curves','Reliability by probability bin'][i-10]+' · clean holdouts',fig,ax,['Precision','True-positive rate','Observed frequency'][i-10])
fig,ax=axes()
for d in ds:ax.plot([0,1,5,10],(mat[d].iloc[0]-mat[d].iloc[:4])*100,marker='o',label=d)
ax.set_xlabel('Maximum duration noise (%)')
save(13,'Accuracy loss relative to clean measurements',fig,ax,'Percentage points')
fig,ax=axes()
risk[risk.policy.isin(['Original','Optimized','Logistic','U'])].pivot_table(index='coverage',columns='policy',values='risk').plot(ax=ax,marker='o')
save(14,'Error among automatically accepted flows',fig,ax,'Selective risk')
fig,ax=axes()
risk[risk.coverage==.8].pivot_table(index='policy',columns='dataset',values='aurc').plot.bar(ax=ax,rot=20)
save(15,'Risk ranking across all conditions',fig,ax,'Mean AURC')
fig,ax=axes()
xai.pivot_table(index='condition',columns='dataset',values='cosine').plot(ax=ax,marker='o')
save(16,'SHAP stability against clean explanations',fig,ax,'Cosine similarity')
fig,ax=axes()
cost.pivot_table(index='strategy',columns='dataset',values='latency_ms').plot.bar(ax=ax,rot=0)
save(17,'Inference and explanation latency',fig,ax,'Milliseconds per flow')
fig,ax=axes()
for j,d in enumerate(ds):
    z=a[a.dataset==d].sort_values(['condition','seed'])
    ax.errorbar(np.repeat(range(8),3)+.24*(j-1)+np.tile([-.06,0,.06],8),z.gain*100,yerr=np.maximum(0,np.array([z.gain-z.gain_lo,z.gain_hi-z.gain])*100),fmt='.',label=d,capsize=2)
ax.set_xticks(range(8),mat.index)
save(18,'Paired gains and 95% group bootstrap intervals by seed',fig,ax,'Percentage points')
n=nb.v4.new_notebook(metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')))
def md(t):n.cells.append(nb.v4.new_markdown_cell(t))
def code(t):n.cells.append(nb.v4.new_code_cell(t))
def chart(*ids):code(f'plot_saved({list(ids)})')
lowest=a.loc[a.accuracy.idxmin()]
bad=a.loc[a.fpr.idxmax()]
headline=f"""# QACS-IDS | Optimized same-domain results

**{a.accuracy.mean():.2%} mean accuracy** across three datasets, three seeds and eight conditions, up from {a.old_accuracy.mean():.2%} on the same rows. Every flow receives a classification. Each run has equal weight.

| Acceptance check | Result |
|---|---|
| Overall mean at least 90% | {a.accuracy.mean()>=.9} |
| Conditions averaging at least 90% | {sum(mat.overall>=.9)} of 8 |
| Dataset-condition means at least 90% | {(mat[ds]>=.9).sum().sum()} of 24 |
| Individual results at least 90% | {a.passed.sum()} of 72 |
| Balanced accuracy at least 90% | {a.balanced_pass.sum()} of 72 |
| False-positive rate at most 5% | {a.fpr_pass.sum()} of 72 |

The lowest accuracy was {lowest.accuracy:.3%} on {lowest.dataset.upper()} seed {lowest.seed}, {lowest.condition}. The highest false-positive rate was **{bad.fpr:.2%}** on {bad.dataset.upper()} seed {bad.seed}. The detector needs additional validation before use.

This is a benchmark reassessment. The original holdouts were examined in earlier studies. Repeated seeds and conditions share records. No independent confirmation cohort was available."""
md(headline)
src="""from io import StringIO
import base64
import pandas as pd
from IPython.display import display, HTML, Image
def show(df,title=''):
    content = df.to_html(index=False,na_rep='—',float_format=lambda x:f'{x:.5g}')
    content = '<div style="overflow:auto;max-height:470px">'+content+'</div>'
    if title:content = '<details><summary>'+title+'</summary>'+content+'</details>'
    display(HTML(content))
def plot_saved(ids):
    for i in ids:display(Image(data=base64.b64decode(images[i]),width=900))
"""
for k,frame in dict(scores=a,screen=screen,risks=risk,stability=xai,cost=cost,importance=imp).items():
    src+=k+'=pd.read_csv(StringIO('+repr(frame.to_csv(index=False))+'))\n'
src+='images='+repr({i:base64.b64encode((F/f'{i:02d}.png').read_bytes()).decode() for i in range(1,19)})
code(src)
n.cells[-1].metadata.jupyter={'source_hidden':True}
md("""## Gap 1 · Full-coverage classification
All eight conditions use the same held-out observations within each run. Reported scores are fractions unless marked as percentages. A false positive is a benign flow classified as an attack.""")
code("""assert len(scores)==72 and not scores.duplicated(['dataset','seed','condition']).any()
assert scores.n.groupby([scores.dataset,scores.seed]).nunique().eq(1).all()
show(scores.groupby('dataset',as_index=False)[['old_accuracy','accuracy','balanced','macro_f1','recall','fpr','gain']].mean())
show(scores.query("condition=='R0'")[['dataset','seed','n','calibration','threshold','accuracy','balanced','recall','fpr','feasible']])""")
chart(1,2,5)
md("""### Development design
The existing six-feature cohorts and labels were matched in their original order. CIC and TON each use the archived sample of 200,000 rows. Training, calibration, validation and test partitions group identical six-feature tuples. UNSW uses its official 82,332-row test file. Its training and test files contain matching feature tuples, so matching measurements cannot establish independent flows. Labels, attack categories, raw addresses, record IDs and timestamps are excluded. Medians, nonconstant columns and frequency-ordered categorical codes were learned from training data. Unseen categories receive code -1. String-typed byte fields on TON were encoded categorically.

Each model screen used 12,000 training and 2,500 validation observations. RF6 is a small six-feature screening model. The paired baseline in the main results uses the original frozen forests. Voting and grouped out-of-fold stacking combine LightGBM, Extra Trees and XGBoost. Additional screens cover balancing and feature subsets.

LightGBM was chosen for the full development run for efficient native TreeSHAP and training speed. The screen is a comparison, not evidence that LightGBM won every dataset. Each seed used 30 Optuna trials on 14,000 training and 2,000 validation observations. Final fitting used all training rows with an extra 25% sampled for combined recording errors. Calibration used a separate partition. Thresholds from 0.05 to 0.99 were ranked on validation accuracy, worst-condition accuracy, recall, macro-F1, balanced accuracy and calibration. The chosen policy requires mean validation FPR at most 5% and recall at least 90% when feasible. The feasibility column refers to validation only.

The initial soft-penalty results were examined before enforcing the validation constraints. This limits the strength of any generalization claim. No test row was used for fitting or dropped for performance.""")
code("""show(screen.groupby('model',as_index=False)[['accuracy','worst','macro_f1','fpr','score']].mean(),'Validation screening and ablations')
show(screen,'All screening results')""")
chart(6,8,9,10,11,12)
md("""## Gap 2 · Risk fusion
U measures calibrated entropy. D is the scaled average log distance from the training median using robust feature scales. V flags negative primitive measurements. Original reuses historical weights with these updated signals. Optimized minimizes validation area under the risk-coverage curve over a weight grid. Logistic learns validation errors. Lower AURC is better. Risk ranking never modifies the full-coverage accuracy results.""")
code("""show(risks[risks.coverage==.8].groupby(['dataset','policy'],as_index=False)[['aurc','risk','recall','fpr']].mean())""")
chart(15)
md("""## Gap 3 · Selective prediction
The lowest ranked risks are accepted first. Ties follow row order. Rates are conditional on the accepted subset. Undefined rates appear as dashes.""")
code("""show(risks.groupby(['policy','coverage'],as_index=False)[['accuracy','risk','recall','fpr']].mean(),'Matched coverage comparisons')
show(risks,'All seed and condition results')""")
chart(14)
md("""## Gap 4 · Recording errors
R0 uses clean data. R1, R2 and R3 perturb duration by up to 1%, 5% and 10%. R4 removes 5% of durations before median imputation. R5 rounds packet rate to two decimals. R6 rounds duration to milliseconds. R7 combines 5% duration noise, rounding and missingness. Other fields stay fixed, so redundant measurements can preserve accuracy. These tests measure recording errors only.""")
code("""matrix=scores.pivot_table(index='condition',columns='dataset',values='accuracy')
matrix['overall']=matrix.mean(axis=1)
show((matrix*100).reset_index())
show(scores[~scores.fpr_pass | ~scores.balanced_pass][['dataset','seed','condition','accuracy','balanced','recall','fpr']],'Quality targets missed')
show(scores,'All 72 paired results')""")
chart(3,4,13)
md("""## Gap 5 · Explanation reliability
Native LightGBM TreeSHAP contributions sum to the raw model margin before probability calibration. The same 200 flows per seed are compared under eight measurement conditions. Cosine similarity, top-three and top-five overlap, rank correlation and neighbor consistency measure explanation stability. Fidelity measures extra absolute probability change after masking the top three features compared with three random features on the uncalibrated tree model.""")
code("""show(stability.groupby('condition',as_index=False).mean(numeric_only=True).drop(columns='seed'))
show(importance,'Per-model feature importance')
show(stability,'All explanation measurements')""")
chart(7,16)
md("""## Gap 6 · Explanation latency
Each clean 200-flow batch was timed three times in random strategy order. Medians include inference and explanation generation. Event explains the highest validation-defined risk decile above its cutoff. Frozen uses the validation 80th percentile, and adaptive uses the batch 80th percentile. Strict thresholds can select fewer flows when scores tie. Capture and fidelity are undefined for empty inspected subsets. These local timings include system load.""")
code("""show(cost.groupby('strategy',as_index=False)[['latency_ms','shap_ms','saving_pct','capture','explained','fidelity']].mean())
show(cost,'Per-run timing medians')""")
chart(17)
md(f"""## Paired assessment
Each original accuracy was reproduced before comparing predictions. The gain is optimized minus original accuracy. The 95% intervals use 1,000 paired Poisson bootstrap draws by identical six-feature group within each run. Row-level exact McNemar tests with Holm correction across 72 comparisons are exploratory because flows can be dependent. Very small probabilities may round to zero. A one-sided Wilcoxon comparison of three dataset means gives p = {wilcoxon(summary.gain,alternative='greater').pvalue:.4f}. With only three datasets this cannot establish significance at 0.05.""")
chart(18)
code("""show(scores[['dataset','seed','condition','gain','gain_lo','gain_hi','wins','losses','mcnemar_p','p_holm']],'Paired tests and intervals')""")
md("""## Reproduction
The embedded data and saved plots can be viewed offline. Run the notebook to rebuild its tables and display the plots. To train and recompute the plots, use the project environment and run python -B results/v3/within_domain/optimized_v2/run_all.py from the repository root. Completed trials and runs are reused.""")
shell=InteractiveShell.instance()
seq=0
for cell in n.cells:
    if cell.cell_type!='code':continue
    seq+=1
    cell.execution_count=seq
    cell.metadata.jupyter={'source_hidden':True}
    with capture_output() as out:result=shell.run_cell(cell.source)
    result.raise_error()
    cell.outputs=[nb.v4.new_output('display_data',data=o.data,metadata=o.metadata) for o in out.outputs]
nb.validate(n)
assert sum('image/png' in o.data for cell in n.cells for o in cell.get('outputs',[]))==18
book=R/'notebooks/QACS_IDS_Same_Domain_Optimized.ipynb'
nb.write(n,book)
html,_=HTMLExporter(exclude_input=True,exclude_output_prompt=True).from_notebook_node(n)
book.with_suffix('.html').write_text(html,encoding='utf8')
(O/'reports/RESULTS.md').write_text(headline+'\n\n'+mat.to_string()+'\n\n'+summary.to_string(),encoding='utf8')
print(headline)
