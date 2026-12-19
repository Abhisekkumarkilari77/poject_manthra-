from common import *
from sklearn.neighbors import NearestNeighbors,LocalOutlierFactor
from sklearn.ensemble import IsolationForest,HistGradientBoostingClassifier
from sklearn.covariance import MinCovDet
from scipy.special import xlogy
from scipy.stats import rankdata
def calibrate(c,p):return prob(c,p[:,None])
def previous(X,m,z,s,T):
  i=m['i'];l=m['l'];x=X[i]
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
  pp=pred(T)
  return scores(scale(signals(T,pp)))[4]-.5*(calibrate(m['cal'],pp[:,0])>=.5),scores(vs)[4]-.5*(vp>=.5)
def run(s):
 risks=[];pol=[];limits=[];sets=[]
 for r in I[I.seed==s].itertuples():
  m,z,idx,b,raw,X,T,Y=inputs(r);key=ids(r);i=m['i'];j=m['j'];l=m['l'];f=z['final_validation'][:6000]
  rng=np.random.default_rng(s);sc=RobustScaler().fit(X[i,:3]);ref=sc.transform(X[i[:1500],:3])
  kn=NearestNeighbors(n_neighbors=5).fit(ref);cov=MinCovDet(random_state=s).fit(ref+rng.normal(0,1e-5,ref.shape));iso=IsolationForest(n_estimators=30,random_state=s).fit(ref)
  lof=LocalOutlierFactor(novelty=True).fit(ref)
  x=mat(r.source_digest);aux=forest(s+1).fit(X[i,:3],z['y'][i])
  # Source selection rows are held out of both forests. Use cross-fitted training scores for risk learning.
  from sklearn.model_selection import GroupKFold
  oo=np.zeros(len(i))
  for tr,va in GroupKFold(4).split(i,groups=z['group'][i]):oo[va]=prob(forest(s+1).fit(X[i[tr],:3],z['y'][i[tr]]),X[i[va],:3])
  def features(v,a,p,d):
   w=sc.transform(v[:,:3]);u=prob(b['cal'],p[:,None]);h=u>=b['h']
   invalid=(~np.isfinite(a).all(1)|(a[:,:3]<0).any(1)|(a[:,3]<=0)|~np.isclose(a[:,1]+a[:,2],a[:,3]))
   return np.column_stack([-(xlogy(u,u)+xlogy(1-u,1-u))/np.log(2),1-2*abs(u-.5),abs(p-d),cov.mahalanobis(w),kn.kneighbors(w)[0].mean(1),-iso.score_samples(w),-lof.score_samples(w),abs(p-u),((p>.5)!=(d>.5)),invalid,~np.isfinite(a).all(1)]),u,h,invalid
  fit,p,h,_=features(X[i],x[i],b['oo'],oo);err=(h!=z['y'][i])[1500:];fit=fit[1500:];h=h[1500:]
  def scale(v):
   return np.column_stack([(np.searchsorted(np.sort(a),t,'left')+np.searchsorted(np.sort(a),t,'right'))/(2*len(a)) for a,t in zip(fit.T,v.T)])
  A=scale(fit)
  models=[q.fit(A,err) for q in [LR(),RF(32,max_depth=6,min_samples_leaf=30,random_state=s),HistGradientBoostingClassifier(max_iter=35,max_depth=4,random_state=s)]]
  classes=[LR().fit(A[h==k],err[h==k]) if len(np.unique(err[h==k]))==2 else models[0] for k in (0,1)]
  def scores(v,a,D):
   B,u,h,invalid=features(v,a,prob(b['model'],v[:,:3]),prob(aux,v[:,:3]));V=scale(B)
   U=V[:,:3].mean(1);dist=V[:,3:7].mean(1);bad=invalid.astype(float)
   scores=dict(zip('U1 U2 U3 D1 D2 D3 D4 C1 C2 Q1 Q2'.split(),B.T))
   p,q,t=[prob(k,V) for k in models];cl=np.where(h,prob(classes[1],V),prob(classes[0],V))
   scores.update(U=U,D=dist,V=bad,UD=(U+dist)/2,UV=(U+bad)/2,DV=(dist+bad)/2,UDV=(U+dist+bad)/3)
   scores.update(dict(zip(['RF'+str(k) for k in range(9)],[r.wu*B[:,0]+r.wd*D+r.wv*bad,V.mean(1),.5*U+.4*dist+.1*bad,p,q,t,np.median(V[:,:7],1),cl,(cl+p+q+t)/4])))
   return scores,u,h,invalid
  archive=np.load(old(r));S,p,h,bad=scores(T,raw,archive['target_D'][idx])
  W,pv,hv,badv=scores(X[l],x[l],np.zeros(len(l)))
  # V6 and V7 archived ranks recomputed separately for selection and target.
  S['V6']=archive['target_R'][idx];W['V6']=archive['selection_R']
  e=h!=Y;tie=rng.random(len(Y))
  for name,v in S.items():
   o=np.lexsort((tie,v));risks.append(key|dict(method=name,auc=roc_auc_score(e,v),ap=average_precision_score(e,v),aurc=np.mean(e[o].cumsum()/np.arange(1,len(e)+1)),capture=ratio(e[o[16000:]].sum(),e.sum()),collapsed=np.ptp(v)<1e-9,brier=np.mean((v-e)**2) if name in ['RF3','RF4','RF5','RF7','RF8'] else np.nan))
  # Class confidence from a disjoint source calibration reference for set-valued predictions.
  pf=cal(b,X[f]);yf=z['y'][f];loss=np.sort(np.where(yf,1-pf,pf))
  def select_rules(S,p,h):
   risk=S['RF8']
   return [np.zeros(len(p)),S['V6'],risk-.5*h,S['U1'],risk,S['RF7'],risk*np.where(h,1,3),1-np.searchsorted(loss,np.maximum(p,1-p))/len(loss)+np.searchsorted(loss,np.minimum(p,1-p))/len(loss),risk-.25*h,(risk+S['U1'])/2]
  val=select_rules(W,pv,hv);test=select_rules(S,p,h)
  test[2],val[2]=previous(X,m,z,s,T)
  for alpha in [.05,.1,.2]:
   cutoff=loss[int(np.ceil((1-alpha)*(len(loss)+1)))-1]
   neg=p<=cutoff;pos=(1-p)<=cutoff
   sets.append(key|dict(alpha=alpha,coverage=np.where(Y,pos,neg).mean(),singleton=(pos!=neg).mean(),empty=(~pos&~neg).mean()))
  for cap,minimum in [(.05,.8),(.1,.8),(.15,.85),(.1,.95)]:
   choices=[]
   for weight in [0,.1,.25,.5,.75,1]:
    v=W['RF8']-weight*hv
    for cover in sorted(set([minimum,.95,1.])):
     cut=np.quantile(v,cover);ok=(v<=cut)&~badv
     d=metric(z['y'][l][ok],None,hv[ok],False)
     if ok.mean()>=minimum and d['fpr']<=cap:choices.append((d['tp'],-d['fpr'],weight,cut))
   rec=key|dict(cap=cap,minimum=minimum,feasible=bool(choices))
   if choices:
    _,_,weight,cut=max(choices);ok=(S['RF8']-weight*h<=cut)&~bad
    d=metric(Y[ok],None,h[ok],False)
    rec.update(weight=weight,coverage=ok.mean(),recall=d['tp']/Y.sum(),fpr=d['fpr'],transfer_pass=ok.mean()>=minimum and d['fpr']<=cap)
    if cap==.1 and minimum==.8:test[8]=S['RF8']-weight*h;val[8]=W['RF8']-weight*hv
   limits.append(rec)
  for k,(a,v) in enumerate(zip(test,val)):
   o=np.lexsort((tie,a))
   for c in [.5,.6,.7,.75,.8,.85,.9,.95,1]:
    for mode in ['rank','frozen']:
     ok=np.ones(len(Y),bool)
     if k:
      if mode=='rank':ok[o[round(c*len(Y)):]]=False
      elif c<1:ok=a<=np.quantile(v,c)
      ok&=~bad
     d=metric(Y[ok],None,h[ok],False)
     pol.append(key|d|dict(policy='P'+str(k),requested=c,mode=mode,coverage=ok.mean(),auto_recall=d['tp']/Y.sum(),overall_fpr=d['fp']/(Y==0).sum(),workload=1-ok.mean(),missed=Y.sum()-d['tp'],errors_referred=(e&~ok).sum(),correct_referred=(~e&~ok).sum()))
  dump(s,dict(risks=risks,policies=pol,constraints=limits,conformal=sets))
if __name__=='__main__':run(int(sys.argv[1]))

