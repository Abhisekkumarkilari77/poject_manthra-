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
  model=b['model'];ix=np.arange(n)
  def build(a_raw):
   A=transform(a_raw,m['med'][:3]);noisy=a_raw.copy();noisy[:,0]*=rng.uniform(.99,1.01,n)
   phi=exact(np.vstack([A,transform(noisy,m['med'][:3])]),X[i[:12],:3])
   ref=exact(A,X[i[12:24],:3]);pathphi=explain(model,A)
   a=phi[:n];q=phi[n:2*n];top=np.argmax(abs(a),1)
   delta=[]
   for k in range(3):
    aa=A.copy();aa[:,k]=np.median(X[i,k]);delta.append(abs(prob(model,A)-prob(model,aa)))
   delta=np.array(delta).T
   def unit(x,y):return np.nan_to_num((1+cos(x,y))/2,nan=.5)
   def ranks(a):return rankdata(abs(a),axis=1)-2
   components=np.c_[unit(a,q),(top==abs(q).argmax(1)),unit(ranks(a),ranks(q)),unit(abs(a),abs(pathphi[:n])),unit(a,ref)]
   # Independent removal proxy. Ties where all changes are zero are uninformative.
   valid=delta.max(1)>1e-9;success=delta[ix,top]>=delta.max(1)-1e-8
 
   return components[valid],success[valid]
  a,y=build(mat(r.source_digest)[z['final_validation'][2000:2500],:3])
  model_ers=LR().fit(a,y)
  t,yt=build(raw[:n,:3]);score=prob(model_ers,t)
  scores.append(key|dict(auc=roc_auc_score(yt,score) if len(set(yt))==2 else np.nan,n=len(yt),**dict(zip('COSFB',model_ers.coef_[0]))))
 dump(s,dict(learneders=scores))
if __name__=='__main__':run(int(sys.argv[1]))
