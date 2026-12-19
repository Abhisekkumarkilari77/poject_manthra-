from train import *
from sklearn.preprocessing import RobustScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import IsolationForest
from sklearn.covariance import MinCovDet
from sklearn.metrics import roc_auc_score,average_precision_score
from scipy.special import xlogy
from scipy.stats import rankdata
def measures(raw,m,y,r):
 out=[];rng=np.random.default_rng(r.seed)
 for k in range(8):
  x=raw.copy()
  if k in (1,2,3,7):
   a={1:.01,2:.05,3:.1,7:.05}[k];x[:,0]*=rng.uniform(1-a,1+a,len(x))
  if k in (6,7):x[:,0]=x[:,0].round(3)
  if k in (4,7):x[rng.random(len(x))<.05,0]=np.nan
  bad=~np.isfinite(x).all(1)|(x[:,:3]<0).any(1)|~np.isclose(x[:,1]+x[:,2],x[:,3])|(x[:,3]==0)
  x[:,0]=np.where(np.isfinite(x[:,0]),x[:,0],m['med'][0])
  if k not in [0,5]:
   x[:,4]=x[:,3]/np.maximum(x[:,0],1e-6);x[:,10]=np.log1p(x[:,0])
  if k in (5,7):x[:,4]=x[:,4].round()
  p=calibrate(m['cal'],prob(m['base'],trans(x,m['med'])))
  h=p>=.5;d=metric(y,p,full=False)
  if k==0:clean=d;h0=h;p0=p
  out.append(ids(r)|d|dict(condition='R'+str(k),quality_failure=bad.mean(),failures=(~np.isfinite(p)).sum(),consistency=(h0==h).mean(),confidence_drop=np.mean(abs(p0-.5)-abs(p-.5)),balanced_drop=clean['balanced']-d['balanced'],recall_drop=clean['recall']-d['recall'],fpr_increase=d['fpr']-clean['fpr']))
 return out
def order(score,tie):return np.lexsort((tie,score))
def run():
 risks=[];pol=[];noise=[];hist=[];bins=[]
 for (_,s),g in I.groupby(['source_digest','seed']):
  r=next(g.itertuples());z=split(r);m=joblib.load(O/f'models/{r.source_digest[:8]}_{s}.joblib')
  assert set(m['targets'])==set(g.experiment)
  X=trans(mat(r.source_digest),m['med']);i=m['i'];l=m['l'];x=X[i]
  sc=RobustScaler().fit(x);ref=sc.transform(x[:1500])[:,:3]
  kn=NearestNeighbors(n_neighbors=5).fit(ref)
  cov=MinCovDet(random_state=s).fit(ref+np.random.default_rng(s).normal(0,1e-5,ref.shape))
  iso=IsolationForest(n_estimators=32,random_state=s).fit(ref)
  def signals(x,pp):
   p=pp[:,0];a=calibrate(m['cal'],p);v=sc.transform(x)[:,:3]
   q=np.array([np.searchsorted(np.sort(b),t)/len(b) for b,t in zip(ref.T,v.T)])
   return np.column_stack([np.minimum(p,1-p),-(xlogy(p,p)+xlogy(1-p,1-p))/np.log(2),1-abs(2*p-1),pp.std(1),1-abs(2*a-1),kn.kneighbors(v)[0].mean(1),cov.mahalanobis(v),-iso.score_samples(v),abs(q-.5).max(0)])
  # Use a separate calibration partition for mapping forest outputs.
  def pred(x):return np.column_stack([prob(m[k],x) for k in ['base','second']])
  fit=signals(x[1500:],m['oof'][1500:]);err=(calibrate(m['cal'],m['oof'][:,0])>=.5)!=z['y'][i];err=err[1500:]
  def scale(a):return np.column_stack([np.searchsorted(np.sort(b),t,side='right')/len(b) for b,t in zip(fit.T,a.T)])
  lr=LR().fit(scale(fit),err);rf=RF(32,min_samples_leaf=50,max_depth=6,random_state=s).fit(scale(fit),err)
  val=pred(X[l]);vp=calibrate(m['cal'],val[:,0]);vs=scale(signals(X[l],val))
  pl=LR().fit(prob(lr,vs)[:,None],(vp>=.5)!=z['y'][l])
  def scores(v):
   u=v[:,:5].mean(1);d=v[:,5:].mean(1);p=prob(lr,v);c=calibrate(pl,p)
   return [(u+d)/2,.7*u+.3*d,p,c,(c+prob(rf,v))/2]
  def policies(a,p,b):return [np.zeros(len(p)),b,1-abs(2*p-1),a[4],a[4]-.5*(p>=.5),a[4]*np.where(p<.5,3,1),a[3]]
  for r in g.itertuples():
   data=dict(np.load(old(r)));idx=m['targets'][r.experiment];raw=mat(r.target_digest)[idx];y=data['target_y'][idx]
   oldp=data['target_p'][idx];oldh=data['target_label'][idx].astype(bool);oldr=data['target_R'][idx]
   noise+=measures(raw,m,y,r)
   xx=trans(raw,m['med']);pp=pred(xx);p=calibrate(m['cal'],pp[:,0]);h=p>=.5
   features=signals(xx,pp);a=scores(scale(features))
   tie=np.random.default_rng(s).random(len(y))
   methods=dict(zip('U1 U2 U3 U4 U5 D2 D3 D4 D5'.split(),features.T))
   methods.update(D1=data['target_D'][idx],R0=oldr)
   methods.update({'R'+str(k+1):v for k,v in enumerate(a)})
   for name,v in methods.items():
    e=((oldh if name=='R0' else h)!=y);o=order(v,tie);k=int(.8*len(y))
    risks.append(ids(r)|dict(method=name,auc=roc_auc_score(e,v),ap=average_precision_score(e,v),aurc=np.mean(e[o].cumsum()/np.arange(1,len(y)+1)),variance=v.var(),collapsed=np.ptp(v)<1e-10,capture=ratio(e[o[k:]].sum(),e.sum()),ece=ece(e,v) if name in ['R3','R4','R5'] else np.nan))
    if name in ['R0','R5']:
     for b in range(10):
      mask=np.minimum((v*10).astype(int),9)==b
      hist.append(ids(r)|dict(method=name,bin=b,share=mask.mean(),observed=e[mask].mean() if mask.any() else np.nan))
   for b in range(10):
    mask=np.minimum((p*10).astype(int),9)==b
    if mask.any():bins.append(ids(r)|dict(bin=b,confidence=p[mask].mean(),observed=y[mask].mean(),n=mask.sum()))
   for j,(v,w) in enumerate(zip(policies(a,p,oldr),policies(scores(vs),vp,data['selection_R']))):
    predh=oldh if j==1 else h;o=order(v,tie)
    invalid=data['target_hard_invalid'][idx] if j==1 else (~np.isfinite(raw).all(1)|(raw[:,:3]<0).any(1)|(raw[:,3]<=0)|~np.isclose(raw[:,1]+raw[:,2],raw[:,3]))
    for covg in [.7,.8,.85,.9,.95,1.]:
     for mode in ['rank','frozen']:
      threshold=np.inf if covg==1 else np.quantile(w,covg)
      accept=np.ones(len(y),bool)
      if j:
       if mode=='rank':accept[o[round(len(y)*covg):]]=False
       else:accept=v<=threshold
       accept&=~invalid
      d=metric(y[accept],None,predh[accept],False)
      pol.append(ids(r)|d|dict(policy='P'+str(j),mode=mode,requested=covg,coverage=accept.mean(),workload=1-accept.mean(),auto_recall=d['tp']/y.sum(),errors_referred=((~accept)&(predh!=y)).sum(),correct_attacks_referred=((~accept)&predh&(y==1)).sum(),invalid=invalid.sum(),threshold=threshold if mode=='frozen' else np.nan))
  for name,rows in [('gap2/risk_fusion_ablation',risks),('gap2/distributions',hist),('classification/calibration',bins),('gap3/policy_comparison',pol),('gap4/measurement_noise_results',noise)]:save(name,rows)
  print(r.source,s,len(noise),flush=True)
if __name__=='__main__':run()

