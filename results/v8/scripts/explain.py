from common import *
from scipy.stats import rankdata
from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import cdist
from sklearn.linear_model import Ridge
import shap
from sim import quality,cos
def run(s):
 summary=[];audit=[];scores=[];checks=[];importance=[]
 for r in I[I.seed==s].itertuples():
  m,z,idx,b,raw,X,T,Y=inputs(r);i=m['i'];key=ids(r);rng=np.random.default_rng(s);n=500
  A=T[:n,:3];pool=X[z['final_validation'][:2000],:3];L=z['y'][z['final_validation'][:2000]]
  sc=RobustScaler().fit(X[i,:3]);dist=cdist(sc.transform(A),sc.transform(pool));near=dist.argmin(1)
  unique=[];d=dist.copy()
  for row in d:
   k=row.argmin();unique.append(k);d[:,k]=np.inf
  p=cal(b,A);h=p>=b['h'];pdiff=abs(p[:,None]-cal(b,pool)[None,:])
  ix=np.arange(n);radius=np.quantile(NearestNeighbors(n_neighbors=2).fit(sc.transform(pool)).kneighbors(sc.transform(pool))[0][:,1],.95)
  pairs=dict(random=rng.permutation(len(pool))[:n],nearest=near,unique=np.array(unique),restricted=near,probability=(dist+pdiff*5).argmin(1),label_posthoc=np.where(Y[:n,None]==L[None,:],dist,np.inf).argmin(1))
  noisy=raw[:n,:3].copy();noisy[:,0]*=rng.uniform(.99,1.01,n)
  allx=np.vstack([A,transform(noisy,m['med'][:3]),pool]);model=b['model']
  def explain(model,x,bg=None):
   ex=shap.TreeExplainer(model,data=bg,feature_perturbation='tree_path_dependent' if bg is None else 'interventional')
   phi=ex.shap_values(x,check_additivity=False)[:,:,1]
   err=abs(phi.sum(1)+ex.expected_value[1]-prob(model,x))
   audit.append(key|dict(features=x.shape[1],mode='path' if bg is None else 'interventional',max_error=err.max()))
   return phi
  # Exact marginal contributions over all eight coalitions for F3.
  def exact(x,bg):
   V={}
   for mask in range(8):
    a=np.where((mask & (1<<np.arange(3)))>0,x[:,None,:],bg[None,:,:])
    V[mask]=prob(model,a.reshape(-1,3)).reshape(len(x),-1).mean(1)
   phi=np.column_stack([sum((V[k|bit]-V[k])/(6 if k.bit_count()==1 else 3) for k in range(8) if not k&bit) for bit in [1,2,4]])
   audit.append(key|dict(features=3,mode='exact',max_error=abs(phi.sum(1)+V[0]-V[7]).max()))
   return phi
  phi=exact(allx,X[i[:12],:3]);ref=exact(A,X[i[12:24],:3]);pathphi=explain(model,allx)
  for label,v in [('exact',phi),('path',pathphi)]:
   a=v[:n];q=v[2*n:]
   for count in [100,250,500]:
    summary.append(key|dict(method=label,pair='noise',sample=count,matched=count,reuse=0,distance=0)|quality(a[:count],v[n:n+count]))
    for name,j in pairs.items():
     keep=ix[:count]
     if name=='restricted':keep=keep[dist[keep,near[keep]]<=radius]
     if len(keep):
      summary.append(key|dict(method=label,pair=name,sample=count,matched=len(keep),reuse=len(keep)-len(set(j[keep])),distance=dist[keep,j[keep]].mean())|quality(a[keep],q[j[keep]]))
  a=phi[:n];q=phi[n:2*n];top=np.argmax(abs(a),1)
  delta=[]
  for k in range(3):
   aa=A.copy();aa[:,k]=np.median(X[i,k]);delta.append(abs(prob(model,A)-prob(model,aa)))
   aa[:,k]=rng.permutation(A[:,k]);importance.append(key|dict(feature=F[k],importance=abs(a[:,k]).mean(),permutation_accuracy_loss=(h==Y[:n]).mean()-((cal(b,aa)>=b['h'])==Y[:n]).mean()))
  delta=np.array(delta).T
  def unit(x,y):return np.nan_to_num((1+cos(x,y))/2,nan=.5)
  def ranks(a):return rankdata(abs(a),axis=1)-2
  components=np.c_[unit(a,q),(top==abs(q).argmax(1)),unit(ranks(a),ranks(q)),unit(abs(a),abs(pathphi[:n])),unit(a,ref)]
  # Independent removal proxy. Ties where all changes are zero are uninformative.
  valid=delta.max(1)>1e-9;success=delta[ix,top]>=delta.max(1)-1e-8
  for k,weight in enumerate([[.30,.25,.20,.15,.10],[.2]*5,*np.eye(5),*(1-np.eye(5))]):
   ers=components@weight/np.sum(weight)
   scores.append(key|dict(variant=k,mean=ers.mean(),n=valid.sum(),removal_agreement=success[valid].mean(),auc=roc_auc_score(success[valid],ers[valid]) if len(set(success[valid]))==2 else np.nan))
  for cls in [0,1]:
   for ok in [False,True]:
    mask=(h==cls)&((h==Y[:n])==ok)
    if mask.any():checks.append(key|dict(predicted=cls,correct=ok,n=mask.sum(),background=components[mask,4].mean(),noise=components[mask,0].mean()))
  rnd=forest(s).fit(X[i,:3],rng.permutation(z['y'][i]))
  local=[]
  for row in A[:50]:
   xx=row+rng.normal(0,.1,(64,3));local.append(Ridge(alpha=.01).fit(xx,prob(model,xx)).coef_)
  for name,other in [('random_labels',explain(rnd,A)),('local_ridge',np.array(local))]:
   summary.append(key|dict(method=name,pair='sanity',sample=len(other),matched=len(other))|quality(a[:len(other)],other))
  for dim in [6,11]:
   alt=forest(s).fit(X[i,:dim],z['y'][i]);v=explain(alt,np.vstack([T[:n,:dim],X[z['final_validation'][:2000][near],:dim]]))
   groups=[[0],[1,2],[3],[4],[5]] if dim==6 else [[0,10],[1,2],[3,9],[4],[5,6,7,8]]
   for label,w in [('raw',v),('grouped',np.column_stack([v[:,g].sum(1) for g in groups]))]:
    summary.append(key|dict(method=f'F{dim}_{label}',pair='nearest',sample=n,matched=n)|quality(w[:n],w[n:]))
  dump(s,dict(stability=summary,additivity=audit,ers=scores,strata=checks,importance=importance));print(s,r.experiment,flush=True)
if __name__=='__main__':run(int(sys.argv[1]))
