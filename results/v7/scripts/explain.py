from train import *
import shap,time
from scipy.stats import rankdata
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler
def cos(a,b):
 den=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
 return np.divide((a*b).sum(1),den,out=np.full(len(a),np.nan),where=den>0)
def quality(a,b):
 x,y=abs(a),abs(b);i,j=np.triu_indices(x.shape[1],1)
 u,v=[np.sign(z[:,i]-z[:,j]) for z in (x,y)]
 r,t=[rankdata(z,axis=1) for z in (x,y)]
 h,k=[np.argsort(-z,axis=1)[:,:3] for z in (x,y)]
 return dict(cosine=np.nanmean(cos(a,b)),top1=np.mean(h[:,0]==k[:,0]),top3=np.mean((h[:,:,None]==k[:,None,:]).any(2)),spearman=np.nanmean(cos(r-r.mean(1)[:,None],t-t.mean(1)[:,None])),kendall=np.nanmean(cos(u,v)))
def grouped(p):return np.column_stack([p[:,ix].sum(1) for ix in [[0,10],[1,2],[3,9],[4],[5,6,7,8]]])
def run():
 rows=[];groups=[];audit=[]
 part=sys.argv[1] if len(sys.argv)>1 else ''
 for (_,s),g in I.groupby(['source_digest','seed']):
  if part and part!=str(s):continue
  r=next(g.itertuples());rng=np.random.default_rng(s);z=split(r)
  f=O/f'models/{r.source_digest[:8]}_{s}.joblib'
  while not f.exists():time.sleep(3)
  m=joblib.load(f);i=m['i'];model=m['base'];med=m['med']
  X=trans(mat(r.source_digest),med);x=X[i];y=z['y'][i]
  sc=RobustScaler().fit(x);pool=X[z['final_validation']]
  nn=NearestNeighbors(n_neighbors=1).fit(sc.transform(pool))
  A=[];N=24
  for t in g.itertuples():
   raw=mat(t.target_digest)[m['targets'][t.experiment][:N]].copy()
   clean=trans(raw,med);raw[:,0]*=rng.uniform(.99,1.01,N)
   raw[:,4]=raw[:,3]/np.maximum(raw[:,0],1e-6);raw[:,10]=np.log1p(raw[:,0])
   A.extend([clean,trans(raw,med),pool[nn.kneighbors(sc.transform(clean),return_distance=False).ravel()]])
  A=np.vstack(A);p=prob(model,A)
  # Align thresholds with float32 feature comparisons without crossing the original split.
  for tree in model.estimators_:
   th=tree.tree_.threshold
   t32=th.astype(np.float32)
   th[:]=np.where(t32>th,np.nextafter(t32,np.float32(-np.inf)),t32)
  assert np.array_equal(prob(model,A),p)
  assert np.array_equal(prob(joblib.load(f)["base"],x),prob(model,x))
  _,inv,cnt=np.unique(z['group'][i],return_inverse=True,return_counts=True);w=1/cnt[inv];w=w/w.sum()
  def explain(bg):
   start=time.perf_counter()
   ex=shap.TreeExplainer(model,shap.maskers.Independent(bg,max_samples=len(bg)),feature_perturbation='interventional')
   phi=ex.shap_values(A,check_additivity=False)[:,:,1]
   return phi,ex.expected_value[1],time.perf_counter()-start
  reps=[explain(x[rng.choice(len(x),50,False)]) for _ in range(10)]
  ref=explain(x[rng.choice(len(x),100,False)])[0]
  def record(method,size,runs):
   stack=np.array([a[0] for a in runs]);phi=stack.mean(0);base=np.mean([a[1] for a in runs])
   err=abs(phi.sum(1)+base-p)
   assert np.isfinite(err).all() and err.max()<1e-4,err.max()
   for l,t in enumerate(g.itertuples()):
    sl=slice(l*3*N,(l+1)*3*N);a,b,c=np.split(phi[sl],3)
    key=ids(t)|dict(method=method,size=size,K=len(runs))
    audit.append(key|dict(max_error=max(err[sl]),expected=base,seconds_batch=sum(a[2] for a in runs),variance=stack[:,sl].var(0).mean()))
    B=np.nanmean(cos(a,ref[sl][:N]));fid=1-err[sl].mean()
    for cond,other in [('noise',b),('cross',c)]:
     q=quality(a,other)
     ers=.15*(1+q['cosine'])+.25*q['top3']+.1*(1+q['spearman'])+.15*fid+.05*(1+B)
     rows.append(key|dict(condition=cond,background=B,fidelity=fid,ERS=ers)|q)
     groups.append(key|dict(condition=cond)|quality(grouped(a),grouped(other)))
  for k in [1,3,5,10]:record('multi',50,reps[:k])
  for n in [25,50,100,200]:
   from sklearn.model_selection import train_test_split
   st=train_test_split(np.arange(len(y)),train_size=n,stratify=y,random_state=s)[0]
   # Cluster observed rows in scaled space. Select the closest observed member.
   sub=rng.choice(len(x),3000,False);xs=sc.transform(x[sub])
   km=KMeans(n,n_init=1,random_state=s).fit(xs)
   cent=[];mids=[]
   from scipy.spatial.distance import cdist
   for h in range(n):
    ix=np.flatnonzero(km.labels_==h);v=xs[ix]
    cent.append(sub[ix[np.linalg.norm(v-km.cluster_centers_[h],axis=1).argmin()]])
    mids.append(sub[ix[cdist(v,v).sum(1).argmin()]])
   for name,idx in [('random',rng.choice(len(x),n,False)),('stratified',st),('cluster',cent),('medoid',mids),('group',rng.choice(len(x),n,False,p=w))]:
    record(name,n,[explain(x[idx])])
  save('gap5/'+part+'explanation_reliability',rows);save('gap5/'+part+'grouped_feature_results',groups);save('gap5/'+part+'shap_correctness_audit',audit)
  print(r.source,s,len(rows),flush=True)
if __name__=='__main__':run()



