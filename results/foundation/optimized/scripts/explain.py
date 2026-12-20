from fit import *
from scipy.spatial.distance import cdist
from math import comb
import tracemalloc
from sim import cos,quality
def run(s):
 costs=[];matches=[];audit=[];reliability=[]
 for r in I[I.seed==s].itertuples():
  key=ids(r);tag=f'{r.experiment}_{s}';m,z,_=data(r)
  b=joblib.load(B/f'{r.source_digest[:8]}_{s}.joblib');n=b['n']
  saved=np.load(B/(tag+'.npz'));idx=saved['idx'][:500];Y=saved['y'][:500];h=saved['h'][:500];risk=np.load(B/(tag+'_scores.npz'))['fusion'][:500]
  rng=np.random.default_rng(s);i=m['i'];f=z['final_validation'][:1500]
  def primitives(d,k,ds,role):
   a=mat(d)[k,:3];p=protocol(d,ds,role)[k]
   return np.c_[a,np.array([{'tcp':0,'udp':1,'icmp':2,'unknown':3}[t] for t in p])] if n>3 else a
  target=primitives(r.target_digest,idx,r.target,'tgt');train=primitives(r.source_digest,i,r.source,'src');pool=primitives(r.source_digest,f,r.source,'src')
  dim=target.shape[1];model=b['model']
  def design(a):
   t,u,v=a[:,:3].T;total=u+v;den=np.where(total>0,total,np.nan)
   x=np.c_[t,u,v,total,total/np.maximum(t,1e-6),u/(v+1),u-v,u/den,v/den,np.log1p(total),np.log1p(np.maximum(t,0))].astype('float32')
   return enc(transform(x,b['med']),np.array(['tcp','udp','icmp','unknown'])[a[:,-1].astype(int)] if dim==4 else None,n)
  # Original endpoint values are preserved to avoid recomputation rounding differences.
  xt=enc(transform(mat(r.target_digest)[idx],b['med']),protocol(r.target_digest,r.target,'tgt')[idx],n)
  def explain(a,block,mod,endpoint=None):
   bg=train[block];V=[];last=2**dim-1
   for k in range(last+1):
    if k==last:
     V.append(prob(mod,endpoint if endpoint is not None else design(a)));continue
    if not k:V.append(np.full(len(a),prob(mod,design(bg)).mean()));continue
    hybrid=np.where((k&(1<<np.arange(dim)))>0,a[:,None,:],bg[None,:,:])
    V.append(prob(mod,design(hybrid.reshape(-1,dim))).reshape(len(a),-1).mean(1))
   phi=np.column_stack([sum((V[k|bit]-V[k])/(dim*comb(dim-1,k.bit_count())) for k in range(last) if not k&bit) for bit in 1<<np.arange(dim)])
   return phi,abs(V[-1]-V[0]-phi.sum(1)).max()
  ids0=np.arange(500);random=rng.permutation(500)[:100];rank=np.lexsort((rng.random(500),-risk))[:100]
  for name,ix in [('all',ids0),('random',random),('fusion',rank)]:
   tracemalloc.start();start=time.perf_counter()
   val,err=explain(target[ix],np.arange(3),model,xt[ix]);elapsed=time.perf_counter()-start
   peak=tracemalloc.get_traced_memory()[1];tracemalloc.stop()
   costs.append(key|dict(policy=name,calls=len(ix),seconds=elapsed,python_peak_bytes=peak,error_capture=ratio((Y[ix]!=h[ix]).sum(),(Y!=h).sum()),attack_share=Y[ix].mean(),max_error=err))
   if name=='all':phi=val
  assert np.allclose(prob(model,xt),saved['raw'][:500])
  alt,_=explain(target,np.arange(3,6),model,xt)
  def embed(v):
   a=np.sign(v[:,:3])*np.log1p(abs(v[:,:3]))
   return np.c_[a,np.eye(4)[v[:,3].astype(int)]] if dim==4 else a
  sc=RobustScaler().fit(embed(train));dist=cdist(sc.transform(embed(target)),sc.transform(embed(pool)))
  nearest=dist.argmin(1);u=dist.copy();unique=[]
  for row in u:
   pick=row.argmin();unique.append(pick);u[:,pick]=np.inf
  srcphi,_=explain(pool,np.arange(3),model)
  for method,j in [('random',rng.permutation(len(pool))[:500]),('repeated',nearest),('unique',np.array(unique)),('restricted',nearest)]:
   ds=dist[ids0,j]
   for band,ok in [('all',np.ones(500,bool)),('close',ds<=.25),('mid',(ds>.25)&(ds<=1)),('far',ds>1)]:
    if method=='restricted':ok&=ds<=.25
    a=ok.sum()
    matches.append(key|dict(method=method,band=band,retained=a,unmatched=500-a,reused=a-len(set(j[ok])),distance=ds[ok].mean() if a else np.nan)| (quality(phi[ok],srcphi[j[ok]]) if a else {}))
  shuffled=clone(model).fit(enc(transform(mat(r.source_digest)[i],b['med']),protocol(r.source_digest,r.source,'src')[i],n),rng.permutation(z['y'][i]))
  rnd,_=explain(target,np.arange(3),shuffled,xt)
  changes=[]
  for k in range(dim):
   v=target.copy();v[:,k]=np.median(train[:,k]) if k<3 else np.bincount(train[:,k].astype(int)).argmax()
   changes.append(abs(prob(model,design(v))-prob(model,xt)))
  delta=np.array(changes).T;valid=delta.max(1)>1e-9
  agree=delta[ids0,abs(phi).argmax(1)]>=delta.max(1)-1e-8
  sim=cos(phi,alt);ok=valid&np.isfinite(sim)
  audit.append(key|dict(players=dim,randomisation_cosine=np.nanmean(cos(phi,rnd)),background_cosine=np.nanmean(sim),informative=ok.sum(),removal_agreement=agree[ok].mean() if ok.any() else np.nan,stability_auc=roc_auc_score(agree[ok],sim[ok]) if len(set(agree[ok]))>1 else np.nan))
  for correct in [True,False]:
   mask=(h==Y)==correct
   if mask.any():reliability.append(key|dict(correct=correct,rows=mask.sum(),cosine=np.nanmean(sim[mask]),top1=np.mean(abs(phi[mask]).argmax(1)==abs(alt[mask]).argmax(1))))
  print(tag,flush=True)
 for k,t in [('cost',costs),('matches',matches),('explanation',audit),('correctness',reliability)]:pd.DataFrame(t).to_csv(B/f'{k}_{s}.csv',index=False)
if __name__=='__main__':run(int(sys.argv[1]))
