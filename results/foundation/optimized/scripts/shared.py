from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'results/v8/scripts'))
from common import *
P=ROOT/'results/foundation';A=P/'alignment';B=P/'optimized';B.mkdir(exist_ok=True)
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
