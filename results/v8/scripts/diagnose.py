from common import *
from scipy.stats import wasserstein_distance,ks_2samp
from scipy.spatial.distance import jensenshannon,cdist
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import rbf_kernel
from scipy.linalg import eigh
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPClassifier
def root(a,p):
 e,v=np.linalg.eigh(np.cov(a.T)+np.eye(3)*1e-4)
 return (v*e**p)@v.T
def run(s):
 shifts=[];domain=[];adapt=[];lodo=[];err=[]
 for r in I[I.seed==s].itertuples():
  m,z,idx,b,raw,X,T,Y=inputs(r);i=m['i'];x=X[i];y=z['y'][i];key=ids(r)
  p=cal(b,T);h=p>=b['h']
  for name,a in [('all',np.ones(len(Y),bool)),('zero_duration',raw[:,0]==0),('one_way',raw[:,2]==0),('two_way',raw[:,2]>0)]:
   if a.sum():err.append(key|dict(category=name,n=a.sum(),true_share=Y[a].mean(),attack_share=h[a].mean(),collapse=abs(h[a].mean()-.5)>.45)|metric(Y[a],p[a],h[a],False))
  for f,u,v in zip(F,x.T,T.T):
   edges=np.unique(np.r_[-np.inf,np.quantile(u,np.arange(.1,1,.1)),np.inf])
   a,c=[(np.histogram(w,edges)[0]+.5)/(len(w)+.5*(len(edges)-1)) for w in [u,v]]
   shifts.append(key|dict(feature=f,ks=ks_2samp(u,v).statistic,wasserstein=wasserstein_distance(u,v),js=jensenshannon(a,c)**2,psi=((a-c)*np.log(a/c)).sum()))
  x=x[:,:3];t=T[:,:3]
  a,c=x[:512],t[:512]
  mmd=rbf_kernel(a).mean()+rbf_kernel(c).mean()-2*rbf_kernel(a,c).mean()
  u,v,yy,yt=train_test_split(np.vstack([x,t]),np.repeat([0,1],len(t)),test_size=.3,random_state=s)
  domain.append(key|dict(mmd2=mmd,domain_auc=roc_auc_score(yt,prob(forest(s).fit(u,yy),v))))
  # Adapt only on unlabeled rows outside the matched evaluation sample and its feature groups.
  archive=np.load(old(r));groups=archive['target_group']
  pool=np.flatnonzero(~np.isin(groups,groups[idx]))
  chosen=np.random.default_rng(s).choice(pool,min(10000,len(pool)),False)
  a=transform(mat(r.target_digest)[chosen],m['med'])[:,:3]
  assert len(a)>100
  def test(name,u,v,w=None):
   mod=forest(s).fit(u,y,sample_weight=w);pr=prob(mod,v)
   adapt.append(key|dict(method=name,adapt_rows=len(a) if name!='control' else 0)|metric(Y,pr))
  test('control',x,t)
  test('CORAL',(x-x.mean(0))@root(x,-.5)@root(a,.5)+a.mean(0),t)
  test('standardised',(x-x.mean(0))/(x.std(0)+1e-6),(t-a.mean(0))/(a.std(0)+1e-6))
  q=prob(LR(class_weight='balanced').fit(np.vstack([x,a]),np.r_[np.zeros(len(x)),np.ones(len(a))]),x)
  test('importance',x,t,np.clip(q/(1-q+1e-7),.1,10))
  delta=x.mean(0)-a.mean(0);u=np.vstack([x,a]);_,w=eigh(np.outer(delta,delta)+np.eye(3)*.01,np.cov(u.T)+np.eye(3)*1e-6)
  test('linear_TCA',x@w[:,:2],t@w[:,:2])
  _,_,v=np.linalg.svd(delta[None,:]);test('mean_invariant',x@v[1:].T,t@v[1:].T)
  if r.experiment in ('E1','E2','E3'):
   other=next(o for o in I.itertuples() if o.seed==s and o.target==r.target and o.source!=r.source)
   mm,zz,_=data(other);ii=mm['i']
   both=np.vstack([x,transform(mat(other.source_digest)[ii],mm['med'])[:,:3]])
   for method,xx,yy in [('single',x,y),('pooled',both,np.r_[y,zz['y'][ii]])]:
    pr=prob(forest(s).fit(xx,yy),t)
    lodo.append(key|dict(target=r.target,method=method)|metric(Y,pr))
  dump(s,dict(shift=shifts,domain=domain,adapt=adapt,lodo=lodo,errors=err))
if __name__=='__main__':run(int(sys.argv[1]))
