from shared import *
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.base import clone
import time
def enc(x,p,n):
 return extend(x,3 if n<10 else 11,p,'base' if n==3 else 'full')
def model_prob(b,x):
 p=prob(b['model'],x)
 return prob(b['cal'],p[:,None])
def go(s):
 grid=[];audit=[];bins=[]
 for d,g in I[I.seed==s].groupby('source_digest'):
  start=time.perf_counter()
  r=next(g.itertuples());m,z,_=data(r);i,j,l=[m[k] for k in 'ijl'];f=z['final_validation']
  for k,part in zip([i,j,l],['train','calibration','selection']):assert np.isin(k,z[part]).all()
  assert sum(len(np.unique(z['group'][a])) for a in [i,j,l,f])==len(np.unique(z['group'][np.r_[i,j,l,f]]))
  raw=mat(d);med=np.nanmedian(raw[i],0);assert np.allclose(med,m['med'])
  X=transform(raw,med);ps=protocol(d,r.source,'src');y=z['y'];panel=[]
  for n in [3,4,12]:
   a=enc(X,ps,n)
   for name,model in [('LR',LR(max_iter=500,class_weight='balanced')),('ET',forest(s)),('Hist',HistGradientBoostingClassifier(max_iter=45,max_leaf_nodes=15,early_stopping=False,random_state=s,class_weight='balanced'))]:
    model.fit(a[i],y[i]);c=LR().fit(prob(model,a[j])[:,None],y[j])
    p=prob(c,prob(model,a[l])[:,None]);cut=source_threshold(y[l],p)
    score=metric(y[l],p,p>=cut,False)
    b=dict(model=model,cal=c,cut=cut,n=n,name=name,score=score['balanced'],med=med)
    panel.append(b)
  # Commit selection to disk before evaluating target outcomes.
  b=max(panel,key=lambda t:t['score']);a=enc(X,ps,b['n'])
  oof=np.zeros(len(i))
  for tr,va in GroupKFold(4).split(i,groups=z['group'][i]):
   oof[va]=prob(clone(b['model']).fit(a[i[tr]],y[i[tr]]),a[i[va]])
  b['oof']=prob(b['cal'],oof[:,None])
  tag=f'{d[:8]}_{s}';joblib.dump(b,B/f'{tag}.joblib')
  audit.append(dict(tag=tag,source=r.source,seed=s,source_digest=d,directions=len(g),group_overlap=0,model=b['name'],features=b['n'],threshold=b['cut'],source_balanced=b['score'],validation_balanced=metric(y[f],None,model_prob(b,a[f])>=b['cut'],False)['balanced'],index_hash=hashlib.sha256(np.r_[i,j,l,f].tobytes()).hexdigest(),fit_seconds=time.perf_counter()-start))
  for t in g.itertuples():
   idx=m['targets'][t.experiment];assert sha(old(t))==t.cache_sha256
   dat=np.load(old(t));yt=dat['target_y'][idx];pt=protocol(t.target_digest,t.target,'tgt')[idx]
   xt=transform(mat(t.target_digest)[idx],med)
   for cand in panel:
    x=enc(xt,pt,cand['n']);p0=prob(cand['model'],x);pc=prob(cand['cal'],p0[:,None])
    key=ids(t)|dict(tag=tag,features=cand['n'],model=cand['name'],selected=cand is b,source_score=cand['score'])
    for mode,p,h in [('raw',p0,p0>=.5),('calibrated',pc,pc>=cand['cut'])]:
     v=metric(yt,p,h)
     grid.append(key|v|dict(mode=mode,brier=np.mean((p-yt)**2),share=h.mean(),passed=v['balanced']>=.65 and v['recall']>=.65 and v['fpr']<=.2 and .05<=h.mean()<=.95))
     if cand is b:
      for k in range(10):
       mask=np.minimum((p*10).astype(int),9)==k
       if mask.any():bins.append(ids(t)|dict(mode=mode,bin=k,n=mask.sum(),confidence=p[mask].mean(),observed=yt[mask].mean()))
    if cand is b:np.savez_compressed(B/f'{t.experiment}_{s}.npz',idx=idx,raw=p0,p=pc,y=yt,h=pc>=b['cut'],groups=dat['target_group'][idx])
  print(tag,b['name'],b['n'],flush=True)
 for k,t in [('grid',grid),('audit',audit),('bins',bins)]:pd.DataFrame(t).to_csv(B/f'{k}_{s}.csv',index=False)
if __name__=='__main__':go(int(sys.argv[1]))
