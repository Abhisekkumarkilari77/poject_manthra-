from fit import *
from sklearn.metrics import roc_auc_score,average_precision_score
from sklearn.neighbors import NearestNeighbors
from scipy.special import xlogy
def flag(x):return (~np.isfinite(x).all(1))|(x[:,:3]<0).any(1)|(x[:,3]<=0)|~np.isclose(x[:,1]+x[:,2],x[:,3])
def aurc(e,v,tie):
 order=np.lexsort((tie,v))
 return np.mean(e[order].cumsum()/np.arange(1,len(e)+1))
def interval(v,g,seed):
 # Resample group totals using Poisson weights, bounded batches.
 _,ix=np.unique(g,return_inverse=True);n=np.bincount(ix);k=np.bincount(ix,weights=v)
 rng=np.random.default_rng(seed);out=[]
 for _ in range(25):
  w=rng.poisson(1,(20,len(n)));den=w@n;out.extend(((w@k)[den>0]/den[den>0]).tolist())
 return np.quantile(out,[.025,.975])
def run(s):
 risks=[];pol=[];limits=[];slices=[];quality=[]
 for d,g in I[I.seed==s].groupby('source_digest'):
  r=next(g.itertuples());m,z,_=data(r);i=m['i'];f=z['final_validation'];b=joblib.load(B/f'{d[:8]}_{s}.joblib')
  x=mat(d);X=transform(x,b['med']);sc=RobustScaler().fit(X[i,:3]);kn=NearestNeighbors(n_neighbors=5).fit(sc.transform(X[i[:2000],:3]))
  def sig(p,X,x):
   return np.c_[-(xlogy(p,p)+xlogy(1-p,1-p))/np.log(2),kn.kneighbors(sc.transform(X[:,:3]))[0].mean(1),flag(x)]
  fit=sig(b['oof'][2000:],X[i[2000:]],x[i[2000:]]);ref=np.sort(fit[:,1])
  def scale(a):
   a[:,1]=np.searchsorted(ref,a[:,1])/len(ref);return a
  lr=LR().fit(scale(fit),(b['oof'][2000:]>=b['cut'])!=z['y'][i[2000:]])
  def ranks(a):
   u,d,v=a.T
   return dict(U=u,D=d,V=v,UD=(u+d)/2,UV=(u+v)/2,DV=(d+v)/2,equal=a.mean(1),historical=r.wu*u+r.wd*d+r.wv*v,fusion=prob(lr,a))
  pf=model_prob(b,enc(X[f],protocol(d,r.source,'src')[f],b['n']));hf=pf>=b['cut'];yf=z['y'][f]
  val=ranks(scale(sig(pf,X[f],x[f])));vtie=np.random.default_rng(s).random(len(f))
  best=min(['U','D','V'],key=lambda k:aurc(hf!=yf,val[k],vtie))
  for t in g.itertuples():
   key=ids(t);tag=f'{t.experiment}_{s}';data0=dict(np.load(B/(tag+'.npz')));idx=data0['idx'];Y=data0['y'];h=data0['h'];p=data0['p'];groups=data0['groups'];e=Y!=h
   raw=mat(t.target_digest)[idx];pt=protocol(t.target_digest,t.target,'tgt')[idx]
   src=t.target_digest if t.target=='cic' else ('ton' if t.target=='ton' else 'unsw_tgt')
   native=pd.read_parquet(B/(src+'.parquet')).native.to_numpy(dtype=str)[idx]
   assert np.array_equal(~np.isin(np.char.lower(native.astype('U')),['normal','benign']),Y.astype(bool))
   for field,values in [('native',native),('protocol',pt),('class',Y)]:
    for k in np.unique(values):
     mask=values==k;counts=metric(Y[mask],None,h[mask],False)
     lo,hi=interval(e[mask],groups[mask],s)
     slices.append(key|counts|dict(kind=field,value=k,rows=mask.sum(),groups=len(np.unique(groups[mask])),missing=(~np.isfinite(raw[mask])).any(1).mean(),unknown=(pt[mask]=='unknown').mean(),error_low=lo,error_high=hi))
   a=scale(sig(p,transform(raw,b['med']),raw));test=ranks(a);test['historical']=a@np.array([t.wu,t.wd,t.wv]);tie=np.random.default_rng(s).random(len(Y))
   np.savez_compressed(B/(tag+'_scores.npz'),**test,invalid=flag(raw))
   for k,v in test.items():
    risks.append(key|dict(method=k,control=best,aurc=aurc(e,v,tie),auc=roc_auc_score(e,v),ap=average_precision_score(e,v),capture=e[np.lexsort((tie,v))[-4000:]].sum()/e.sum(),collapse=np.ptp(v)==0,brier=np.mean((e-v)**2) if k=='fusion' else np.nan))
   for policy,k in [('automatic','U'),('uncertainty','U'),('single',best),('fusion','fusion')]:
    order=np.lexsort((tie,test[k]));invalid=flag(raw);vv=val[k];bad=val['V'].astype(bool)
    def measure(ok):
     q=metric(Y[ok],None,h[ok],False)
     return q|dict(coverage=ok.mean(),workload=1-ok.mean(),auto_recall=q['tp']/Y.sum(),overall_fpr=q['fp']/(Y==0).sum(),attacks_referred=Y[~ok].sum(),errors_referred=e[~ok].sum())
    for c in [.7,.8,.85,.9,.95,1.]:
     for mode in ['rank','frozen']:
      ok=np.ones(len(Y),bool)
      if policy!='automatic':
       if mode=='rank':ok[order[round(c*len(Y)):]]=False
       else:ok=test[k]<=np.quantile(vv,c)
       ok&=~invalid
      pol.append(key|dict(policy=policy,mode=mode,requested=c)|measure(ok))
    if policy=='automatic':continue
    candidates=[]
    for cut in np.unique(np.r_[np.quantile(vv,np.linspace(.8,1,41)),np.inf]):
     ok=(vv<=cut)&~bad
     q=metric(yf[ok],None,hf[ok],False)
     candidates.append((q['tp'],-q['fpr'],ok.mean(),cut))
    for cap in [.05,.1,.15]:
     for c in [.8,.95]:
      pool=[w for w in candidates if -w[1]<=cap and w[2]>=c]
      record=key|dict(policy=policy,cap=cap,minimum=c,feasible=bool(pool))
      if pool:
       cut=max(pool)[-1];out=measure((test[k]<=cut)&~invalid)
       record.update(out,cut=cut,passes=out['coverage']>=c and out['fpr']<=cap)
      limits.append(record)
   rng=np.random.default_rng(s)
   for k in range(12):
    xx=raw.copy();n=len(xx);dup=0
    if k in [1,2,3,11]:
     amp={1:.01,2:.05,3:.1,11:.05}[k];xx[:,0]*=rng.uniform(1-amp,1+amp,n)
    if k in [4,11]:xx[rng.random(n)<.05,0]=np.nan
    if k==5:xx[:n//10,2]=np.nan
    if k in [6,7,11]:xx[:,0]=xx[:,0].round(2 if k==6 else 3)
    if k==8:xx[:,0]=np.floor(xx[:,0]*1000)/1000
    if k==9:
     events=np.r_[np.arange(n),np.arange(n//10)];dup=len(events)-n;xx=xx[events][np.unique(events,return_index=True)[1]]
    missing=~np.isfinite(xx[:,:3]).all(1)
    if k in [1,2,3,4,5,6,7,8,11]:
     xx[:,:3]=np.where(np.isfinite(xx[:,:3]),xx[:,:3],b['med'][:3])
     duration,u,v=xx[:,:3].T;total=u+v;den=np.where(total>0,total,np.nan)
     xx[:,3:]=np.c_[total,total/np.maximum(duration,1e-6),u/(v+1),u-v,u/den,v/den,np.log1p(total),np.log1p(np.maximum(duration,0))]
    if k in [10,11]:xx[:n//20,3]+=1
    pred=model_prob(b,enc(transform(xx,b['med']),pt,b['n']));hh=pred>=b['cut'];q=metric(Y,pred,hh,False)
    if k==0:assert np.array_equal(hh,h);clean=q
    quality.append(key|q|dict(condition=k,failures=(~np.isfinite(pred)).sum(),flags=(flag(xx)|missing).mean(),duplicates_removed=dup,balanced_loss=clean['balanced']-q['balanced'],recall_loss=clean['recall']-q['recall'],fpr_gain=q['fpr']-clean['fpr'],attack_consistency=(h==hh)[Y==1].mean(),benign_consistency=(h==hh)[Y==0].mean()))
  print(s,d[:8],flush=True)
 for k,t in [('slices',slices),('risk',risks),('policy',pol),('constraints',limits),('quality',quality)]:pd.DataFrame(t).to_csv(B/f'{k}_{s}.csv',index=False)
if __name__=='__main__':run(int(sys.argv[1]))


