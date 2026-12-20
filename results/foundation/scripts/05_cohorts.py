from pathlib import Path
import pandas as pd,numpy as np,hashlib,sys
from zipfile import ZipFile
O=Path(__file__).resolve().parents[1];R=O.parents[1];A=O/'alignment'
sys.path.insert(0,str(R))
from results.v5.alignment import reservoir
def main():
 parts=[];lengths=[];raw=[]
 with ZipFile(R/'Data_sets/CIC-IDS2017.zip') as z:
  for member in z.namelist():
   if not member.endswith('.csv'):continue
   name=Path(member).name
   t=pd.read_parquet(A/(name+'.parquet'))
   assert t.protocol.notna().all() and t.original_row.eq(t.alternate_nonempty_row).all()
   with z.open(member) as stream:
    v=pd.read_csv(stream,usecols=[1,2,3],low_memory=False,encoding='latin1').to_numpy(float)
   assert len(v)==len(t);v[:,0]*=1e-6;raw.append(v.astype('float32'))
   lengths.append(len(t));parts.append(t[['protocol','original_row','exact','status']].assign(member=name))
 full=pd.concat(parts,ignore_index=True);raw=np.vstack(raw);records=[]
 for r in pd.read_csv(R/'results/v5/tables/sample_alignment.csv').itertuples():
  i=reservoir(lengths,r.sampling_seed)
  assert hashlib.sha256(i.tobytes()).hexdigest()==r.position_hash
  cache=np.load(R/f'results/v5/cache/matrices/{r.cohort}.npy')
  assert np.array_equal(cache[:,:3],raw[i])
  sub=full.iloc[i].copy();sub['raw_position']=i;sub['cache_position']=np.arange(len(i))
  sub.to_parquet(A/(r.cohort+'_protocol.parquet'),index=False)
  records.append(dict(cohort=r.cohort,seed=r.sampling_seed,rows=len(i),position_hash=r.position_hash,primitive_mismatches=0,unresolved=sub.protocol.isna().sum()))
 pd.DataFrame(records).to_csv(A/'cohort_verification.csv',index=False)
 print(len(full),full.protocol.value_counts(),flush=True)
if __name__=='__main__':main()
