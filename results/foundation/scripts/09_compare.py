from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'results/v8/scripts'))
from common import *
P=ROOT/'results/foundation';A=P/'alignment';B=P/'classification';B.mkdir(exist_ok=True)
def protocol(d,dataset,role):
 name=d if dataset=='cic' else ('unsw_'+role if dataset=='unsw' else 'ton')
 f=pd.read_parquet(A/f'{name}_protocol.parquet')
 assert np.array_equal(f.cache_position,np.arange(len(f)))
 if dataset!='cic':
  cached=pd.read_parquet(ROOT/f'results/v3/gap1/cache/{name}.parquet').to_numpy()
  assert np.array_equal(cached[:,:3],mat(d)[:,:3],equal_nan=True)
 else:assert len(f)==len(mat(d))
 return f.canonical.to_numpy()
def extend(x,n,p,mode):
 if mode=='base':return x[:,:n]
 cols=['tcp','udp','icmp','unknown'] if mode=='full' else ['tcp','udp']
 return np.column_stack([x[:,:n],*[p==k for k in cols]]).astype(x.dtype)
def run(s):
 rows=[];slices=[]
 for digest,g in I[I.seed==s].groupby('source_digest'):
  r=next(g.itertuples());m,z,_=data(r)
  i,j,l=[m[k] for k in 'ijl'];y=z['y']
  source=transform(mat(digest),m['med']);ps=protocol(digest,r.source,'src')
  tests=[]
  for t in g.itertuples():
   idx=m['targets'][t.experiment];yt=np.load(old(t))['target_y'][idx]
   pt=protocol(t.target_digest,t.target,'tgt')[idx]
   tests.append((t,transform(mat(t.target_digest)[idx],m['med']),pt,yt))
  for n in [3,6,11]:
   for mode in ['base','full','tcp_udp_only']:
    a=extend(source,n,ps,mode)
    model=forest(s).fit(a[i],y[i])
    c=LR().fit(prob(model,a[j])[:,None],y[j])
    def predict(x):return prob(c,prob(model,x)[:,None])
    cut=source_threshold(y[l],predict(a[l]))
    for t,x,p,yt in tests:
     pr=predict(extend(x,n,p,mode));h=pr>=cut
     key=ids(t)|dict(features='F'+str(n+int(mode!='base')),base=n,mode=mode,threshold=cut)
     from sklearn.metrics import roc_curve
     fp,tp,_=roc_curve(yt,pr,drop_intermediate=False)
     key.update({
      f'diagnostic_recall_ceiling_{int(cap*100):02d}':tp[fp<=cap].max()
      for cap in (.05,.10,.15,.20)
     })
     key['diagnostic_best_balanced']=(1+(tp-fp).max())/2
     rows.append(key|metric(yt,pr,h)|dict(attack_share=h.mean(),collapse=abs(h.mean()-.5)>.45,unknown=(p=='unknown').mean()))
     for k in np.unique(p):
      ix=p==k
      slices.append(key|dict(category=k,rows=ix.sum())|metric(yt[ix],pr[ix],h[ix],False))
  print(s,digest[:8],len(rows),flush=True)
 for name,v in [('runs',rows),('slices',slices)]:pd.DataFrame(v).to_csv(B/f'{name}_{s}.csv',index=False)
if __name__=='__main__':
 import subprocess
 if len(sys.argv)>1:run(int(sys.argv[1]))
 else:
  jobs=[subprocess.Popen([sys.executable,'-B',__file__,str(s)]) for s in [11,22,42]]
  if any([j.wait() for j in jobs]):raise RuntimeError('Incomplete comparison')

