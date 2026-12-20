from shared import *
from scipy.stats import wilcoxon,rankdata
from itertools import product
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def save8(n,t):
 pd.DataFrame(t).to_csv(B/(n+'.csv'),index=False)
def read(k):return pd.read_csv(B/(k+'.csv'))
def main():
 for name,num in dict(grid=324,audit=12,bins=None,slices=None,risk=162,policy=864,constraints=324,quality=216,cost=54,matches=288,explanation=18,correctness=None).items():
  t=pd.concat([read(f'{name}_{s}') for s in [11,22,42]])
  if num:assert len(t)==num,(name,len(t))
  if name!='audit':assert t.groupby(['experiment','seed']).ngroups==18
  save8(name,t)
 g=read('grid');a=g[g.selected & g['mode'].eq('calibrated')].copy();assert len(a)==18
 a['collapsed']=(a.share-.5).abs()>.45
 a['focus']=a.experiment.map(dict(E1='collapse',E2='missed attacks',E3='missed attacks',E4='collapse',E5='false alarms',E6='false alarms'))
 save8('failure_register',a)
 save8('directions',a.groupby(['experiment','focus'])[['balanced','recall','fpr','collapsed','passed','tp','tn','fp','fn']].mean().reset_index())
 save8('direction_sd',a.groupby('experiment')[['balanced','recall','fpr']].std().reset_index())
 save8('panel',g.groupby(['model','features','mode'])[['balanced','recall','fpr','brier','ece','passed']].mean().reset_index())
 r=read('risk');q=read('quality');p=read('policy');c=read('constraints');w=read('cost');m=read('matches')
 assert read('audit').group_overlap.sum()==0 and w.max_error.max()<1e-5 and q.failures.sum()==0
 assert np.allclose(p.workload+p.coverage,1)
 assert p.assign(errors=p.fp+p.fn+p.errors_referred).groupby(['experiment','seed']).errors.nunique().eq(1).all()
 for row in I.itertuples():
  key=f'{row.experiment}_{row.seed}';z=np.load(B/(key+'_scores.npz'))
  assert np.allclose(z['historical'],row.wu*z['U']+row.wd*z['D']+row.wv*z['V'])
  files=[B/(key+'.npz'),B/(key+'_scores.npz')]
 save8('risk_summary',r.groupby('method')[['aurc','auc','ap','capture','collapse']].mean().reset_index())
 save8('policy_summary',p[p.requested==.8].groupby(['mode','policy'])[['coverage','auto_recall','fpr','overall_fpr','workload']].mean().reset_index())
 c['success']=c.passes.eq(True)
 save8('constraint_summary',c.groupby(['policy','cap','minimum'])[['feasible','success']].sum().reset_index())
 save8('cost_summary',w.groupby('policy')[['calls','seconds','python_peak_bytes','error_capture','attack_share']].mean().reset_index())
 save8('matching_summary',m.groupby(['method','band'])[['retained','reused','distance','cosine','top1']].mean().reset_index())
 rng=np.random.default_rng(42);loss=[]
 for k,t in q.groupby('condition'):
  v=t.groupby('experiment')[['balanced_loss','recall_loss']].mean().values
  upper=np.quantile(v[rng.integers(0,6,(10000,6))].mean(1),.95,axis=0)
  loss.append(dict(condition=k,balanced=t.balanced.mean(),recall=t.recall.mean(),balanced_loss=v[:,0].mean(),recall_loss=v[:,1].mean(),upper_balanced=upper[0],upper_recall=upper[1],flags=t['flags'].mean()))
 save8('quality_summary',loss)
 tests=[]
 def compare(name,left,right,col,sign=1):
  x,y=[t.groupby('experiment')[col].mean() for t in (left,right)]
  u=((y-x)*sign).values;assert len(u)==6 and np.isfinite(u).all()
  ranks=rankdata(abs(u[u!=0]));lo,hi=np.quantile(rng.choice(u,(10000,6)).mean(1),[.025,.975])
  tests.append(dict(test=name,before=x.mean(),after=y.mean(),gain=u.mean(),wins=(u>0).sum(),low=lo,high=hi,p=wilcoxon(u).pvalue if len(ranks) else 1,rank_biserial=ratio(np.sign(u[u!=0])@ranks,ranks.sum()),permutation=np.mean(abs((np.array(list(product([-1,1],repeat=6)))*u).mean(1))>=abs(u.mean())-1e-14)))
 v=pd.read_csv(P/'classification/runs.csv')
 compare('G1 balanced',v[v.features=='F3'],a,'balanced')
 compare('G2 AURC',r[r.method==r.control],r[r.method=='fusion'],'aurc',-1)
 pp=p[(p.requested==.8)&(p['mode']=='rank')]
 compare('G3 recall',pp[pp.policy=='single'],pp[pp.policy=='fusion'],'auto_recall')
 mm=m[m.band=='all']
 compare('G5 cosine',mm[mm.method=='repeated'],mm[mm.method=='unique'],'cosine')
 compare('G6 error capture',w[w.policy=='random'],w[w.policy=='fusion'],'error_capture')
 t=pd.DataFrame(tests).sort_values('p');t['holm']=(t.p*np.arange(len(t),0,-1)).cummax().clip(upper=1)
 save8('tests',t);print(t.round(4).to_string(index=False))
 fig,axes=plt.subplots(1,2,figsize=(11,4.4))
 read('directions').set_index('experiment')[['balanced','recall','fpr']].plot.bar(ax=axes[0],color=['#26547c','#209c89','#d67a38'],rot=0)
 axes[0].set_title('Selected model by direction')
 for mode,sub in read('bins').groupby('mode'):
  v=sub.groupby('bin').apply(lambda t:pd.Series({k:np.average(t[k],weights=t.n) for k in ['confidence','observed']}))
  axes[1].plot(v.confidence,v.observed,'o-',label=mode)
 axes[1].plot([0,1],[0,1],'--',color='grey');axes[1].set(xlabel='Predicted attack probability',ylabel='Observed attack share',title='Pooled target calibration');axes[1].legend()
 fig.tight_layout();fig.savefig(B/'comparison.png',dpi=155);plt.close()
if __name__=='__main__':main()
