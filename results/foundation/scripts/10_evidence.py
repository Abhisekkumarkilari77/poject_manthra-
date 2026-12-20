from pathlib import Path
import pandas as pd,numpy as np
from scipy.stats import wilcoxon
import nbformat as nb
from nbconvert import HTMLExporter
O=Path(__file__).resolve().parents[1];R=O.parents[1];B=O/'classification'
def combine(name):
 t=pd.concat([pd.read_csv(B/f'{name}_{s}.csv') for s in (11,22,42)],ignore_index=True)
 t.to_csv(B/f'{name}.csv',index=False)
 return t
def report():
 a=combine('runs');s=combine('slices')
 keys=['experiment','seed','base','mode']
 assert len(a)==162 and not a.duplicated(keys).any() and a.groupby(['base','mode']).size().eq(18).all()
 assert s.groupby(keys).rows.sum().eq(20000).all()
 v=pd.read_csv(R/'results/v8/classification/grid.csv').query("model=='ET'").rename(columns={'features':'base'})
 c=a.query("mode=='base'").merge(v,on=keys[:3],validate='one_to_one')
 assert len(c)==54
 for k in ['tn','fp','fn','tp','threshold']:assert np.allclose(c[k+'_x'],c[k+'_y'],rtol=0,atol=1e-12),k
 a['pass_gate']=(a.balanced>=.65)&(a.recall>=.65)&(a.fpr<=.2)&~a.collapse
 a.to_csv(B/'runs.csv',index=False)
 metrics=['balanced','recall','fpr','macro_f1','collapse','pass_gate']
 for n,by in [('overall',[]),('directions',['experiment'])]:
  t=a.groupby(['base','features','mode']+by)[metrics].mean().reset_index()
  t.to_csv(B/(n+'.csv'),index=False)
  if not by:print(t.round(4).to_string(index=False))
 stats=[];diff=[]
 for base,g in a.groupby('base'):
  z=g.groupby(['experiment','mode'])[metrics].mean()
  delta=z.xs('full',level=1)-z.xs('base',level=1)
  diff.append(delta.reset_index().assign(base=base))
  u=delta.balanced
  stats.append(dict(base=base,mean_delta=u.mean(),wins=(u>0).sum(),worst=u.min(),best=u.max(),p=wilcoxon(u).pvalue if u.abs().sum() else 1))
 t=pd.DataFrame(stats).sort_values('p');t['holm']=(t.p*[3,2,1]).cummax().clip(upper=1)
 t.to_csv(B/'tests.csv',index=False);pd.concat(diff).to_csv(B/'deltas.csv',index=False)
 print(t)
 print('passing runs',a.pass_gate.sum())
 caps=(5,10,15,20)
 for cap in caps:
  col=f'diagnostic_recall_ceiling_{cap:02d}'
  a[f'possible_fpr_{cap:02d}']=a[col]>=.65
 aggregations={'runs':('experiment','size')}
 for cap in caps:
  col=f'diagnostic_recall_ceiling_{cap:02d}'
  aggregations[f'mean_ceiling_fpr_{cap:02d}']=(col,'mean')
  aggregations[f'best_ceiling_fpr_{cap:02d}']=(col,'max')
  aggregations[f'runs_reaching_recall65_fpr_{cap:02d}']=(f'possible_fpr_{cap:02d}','sum')
 diag=a.groupby('experiment').agg(**aggregations).reset_index()
 diag['potentially_feasible']=diag['runs_reaching_recall65_fpr_20']
 diag['best_observed_recall']=diag['best_ceiling_fpr_20']
 diag['mean_ceiling']=diag['mean_ceiling_fpr_20']
 diag.to_csv(B/'threshold_diagnostic.csv',index=False)
 book=nb.v4.new_notebook(metadata={'kernelspec':{'name':'python3','language':'python','display_name':'Python 3'}})
 cells=book.cells;cells.append(nb.v4.new_markdown_cell('# Does protocol improve transfer?\n\nE1–E6 • 11, 22 and 42 • 20,000 matched target rows per run. The full encoding adds one categorical measurement with tcp, udp, icmp and unknown indicators. The sensitivity check uses tcp and udp indicators only. All original rows are retained. Labels were used for verification and scoring only on the target side.'))
 init="""from pathlib import Path
import pandas as pd, sys, subprocess
root=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'results/foundation').is_dir())
folder=root/'results/foundation'
if False:  # Change to True for a full rebuild from local archives
    for script in ['08_protocol','09_compare','10_evidence']:
        subprocess.run([sys.executable,'-B',str(folder/'scripts'/(script+'.py'))],cwd=root,check=True)"""
 cells.append(nb.v4.new_code_cell(init,execution_count=1))
 for i,(name,title) in enumerate([('alignment/additional_cohorts','Exact primitive and label checks. CIC verification is in notebook 01.'),('classification/overall','Means across 18 runs. Collapse and pass_gate are fractions of runs. The feasibility screen requires balanced accuracy and recall at least 65%, FPR at most 20%, and no prediction collapse.'),('classification/deltas','Protocol minus base by direction. Positive FPR differences are worse. Multiply differences by 100 for percentage points.'),('classification/tests','Two-sided paired Wilcoxon tests on six direction means, Holm adjusted across three representations. The benchmarks overlap, so treat tests as exploratory.'),('classification/threshold_diagnostic','Retrospective ROC diagnostic. Counts runs that can reach 65% recall at FPR up to 20% at any observed cutoff. No evaluation cutoff is used in the model.'),('classification/directions','Full breakdown by direction. All 54 control confusion matrices and thresholds reproduced V8.')],2):
  cells.append(nb.v4.new_markdown_cell('## '+title));df=pd.read_csv(O/(name+'.csv')).round(5)
  cells.append(nb.v4.new_code_cell(f"pd.read_csv(folder/'{name}.csv').round(5)",execution_count=i,outputs=[nb.v4.new_output('execute_result',execution_count=i,data={'text/html':df.to_html(),'text/plain':df.to_string()})]))
 nb.validate(book);p=R/'notebooks/02_Cross_Domain_Protocol_Feasibility.ipynb';nb.write(book,p)
 p.with_suffix('.html').write_text(HTMLExporter(exclude_input=True).from_notebook_node(book)[0],encoding='utf8')
if __name__=='__main__':report()

