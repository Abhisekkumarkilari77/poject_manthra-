from core import *
from scipy.stats import wilcoxon,rankdata
from itertools import product
def read(n):return pd.read_csv(O/(n+'.csv'))
def means(t,k):return t.drop(columns=['seed'],errors='ignore').groupby(k).mean(numeric_only=True).reset_index()
def build():
 a=read('classification/metrics');b=read('gap2/risk_fusion_ablation');c=read('gap3/policy_comparison');d=read('gap4/measurement_noise_results');e=read('gap5/explanation_reliability')
 assert [len(t) for t in (a,b,c,d,e)]==[414,288,1512,144,864]
 for k,t,cols in [(1,a,['features','model']),(2,b,['method']),(3,c,['policy','mode','requested']),(4,d,['condition']),(5,e,['method','size','K','condition'])]:
  assert not t.duplicated(['experiment','seed']+cols).any()
  assert t.groupby(cols).size().eq(18).all()
  save(('classification' if k==1 else f'gap{k}')+'/direction_summary',means(t,['experiment']+cols))
 for file,t in [('uncertainty_comparison',b[b.method.str.startswith('U')]),('distribution_shift_comparison',b[b.method.str.startswith('D')]),('risk_calibration',b.dropna(subset=['ece'])),('risk_collapse_audit',b[['experiment','seed','method','collapsed','variance']])]:save('gap2/'+file,t)
 for name,cols in dict(coverage_metrics='coverage accuracy balanced recall fpr',recall_preservation='recall auto_recall correct_attacks_referred',inspection_workload='workload errors_referred invalid',risk_coverage_curves='coverage accuracy auto_recall').items():
  t=c[['experiment','seed','policy','mode','requested']+cols.split()].copy()
  if name=='risk_coverage_curves':t['accepted_error']=1-t.accuracy
  save('gap3/'+name,t)
 save('gap4/historical_results_summary',pd.read_csv('results/v6/gap4/direction_summary_all6.csv'))
 save('gap4/missing_data_results',d[d.condition.isin(['R4','R7'])])
 save('gap4/numerical_stability',d[['experiment','seed','condition','failures','quality_failure']])
 save('gap4/prediction_consistency',d[['experiment','seed','condition','consistency','confidence_drop']])
 save('gap4/robustness_summary',means(d,['condition']))
 save('gap5/background_comparison',e[e.method!='multi']);save('gap5/multi_background_results',e[e.method=='multi'])
 save('gap5/fidelity_results',e[['experiment','seed','method','size','K','condition','fidelity']])
 tests=[];deltas=[]
 def test(g,t,key,metric,base,new,sign=1):
  w=t.pivot(index=['experiment','seed'],columns=key,values=metric)
  v=(w[new]-w[base])*sign;assert len(v)==18 and v.notna().all()
  u=v.groupby(level=0).mean().values
  deltas.extend(v.rename('benefit').reset_index().assign(gap=g).to_dict('records'))
  rng=np.random.default_rng(42)
  lo,hi=np.quantile(rng.choice(u,(10000,6)).mean(1),[.025,.975])
  ranks=rankdata(abs(u[u!=0]))
  p=wilcoxon(u).pvalue if len(ranks) else 1
  perm=np.mean(abs((np.array(list(product([-1,1],repeat=6)))*u).mean(1))>=abs(u.mean())-1e-14)
  tests.append(dict(gap=g,metric=metric,reference=base,candidate=new,baseline=w[base].mean(),estimate=w[new].mean(),benefit=u.mean(),wins=(u>0).sum(),ci_low=lo,ci_high=hi,wilcoxon=p,permutation=perm,rank_biserial=ratio(np.sign(u[u!=0])@ranks,ranks.sum())))
 test(2,b,'method','aurc','R0','R5',-1)
 test(3,c[(c['mode']=='rank')&(c.requested==.8)],'policy','auto_recall','P1','P4')
 test(4,d,'condition','balanced','R0','R1')
 test(5,e[(e.method=='multi')&(e.condition=='cross')],'K','cosine',1,10)
 t=pd.DataFrame(tests).sort_values('wilcoxon');t['holm']=(t.wilcoxon*np.arange(4,0,-1)).cummax().clip(upper=1)
 save('statistics/paired',t);save('statistics/seed_sensitivity',deltas)
 for k in range(2,6):save(f'gap{k}/statistical_tests',t[t.gap==k])
 assert snap()==json.loads((O/'manifests/v6.json').read_text())
 print(t.to_string(index=False))
if __name__=='__main__':build()
