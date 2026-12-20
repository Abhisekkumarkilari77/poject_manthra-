from pathlib import Path
import sys,io,subprocess,zipfile,hashlib,json
import numpy as np,pandas as pd
O=Path(__file__).resolve().parents[1];R=O.parents[1];A=O/'alignment'
sys.path.insert(0,str(R))
from results.v5.alignment import reservoir
M=pd.read_csv(O/'archive_audit/selected_network_files.csv')
H=pd.read_csv(O/'archive_audit/member_integrity.csv').set_index('member')
def run():
 records=[]
 def verify(name,df,cols):
  cache=R/'results/v3/gap1/cache'
  x=pd.read_parquet(cache/(name+'.parquet')).to_numpy()[:,:3]
  y=np.load(cache/(name+'_y.npy'))
  v=df[cols].to_numpy(float).astype('float32')
  mismatch=(~np.isclose(v,x,rtol=0,atol=0,equal_nan=True)).any(1)
  print(name,len(df),mismatch.sum(),(df.label.values!=y).sum(),flush=True)
  assert not mismatch.any() and np.array_equal(df.label.values,y)
  p=df[['member','original_row','proto']].reset_index(drop=True)
  p['canonical']=p.proto.str.lower().str.strip().where(lambda t:t.isin(['tcp','udp','icmp']),'unknown')
  p['cache_position']=np.arange(len(p))
  assert not p.duplicated(['member','original_row']).any()
  p.to_parquet(A/(name+'_protocol.parquet'),index=False)
  records.append(dict(cohort=name,rows=len(p),unknown=(p.canonical=='unknown').sum(),primitive_mismatches=0,label_mismatches=0))
  pd.DataFrame(records).to_csv(A/'additional_cohorts.csv',index=False)
 for r in M[M.dataset=='UNSW-NB15'].itertuples():
  data=subprocess.check_output(['tar','-xOf',str(R/'Data_sets'/r.archive),r.member])
  member=Path(r.member).name
  assert hashlib.sha256(data).hexdigest()==H.loc[member,'sha256']
  df=pd.read_csv(io.BytesIO(data),usecols=['dur','spkts','dpkts','proto','label'])
  df['original_row']=np.arange(len(df));df['member']=member
  verify('unsw_src' if 'training' in member else 'unsw_tgt',df,['dur','spkts','dpkts'])
 lengths=json.loads((R/'results/v3/gap1/quality/ton_quality.json').read_text())['rows_scanned_by_member']
 idx=reservoir(list(lengths.values()),42);offset=0;parts=[]
 with zipfile.ZipFile(R/'Data_sets/ToN-IoT-Processed-Network.zip') as z:
  assert list(lengths)==[k for k in z.namelist() if k.endswith('.csv')]
  for member,n in lengths.items():
   raw=z.read(member);name=Path(member).name
   assert hashlib.sha256(raw).hexdigest()==H.loc[name,'sha256']
   lines=raw.split(b'\n')
   assert len(lines)-1-int(lines[-1]==b'')==n
   pos=np.where((idx>=offset)&(idx<offset+n))[0];ii=idx[pos]-offset
   sub=b'\n'.join([lines[0]]+[lines[k+1] for k in ii])
   del raw,lines
   df=pd.read_csv(io.BytesIO(sub),usecols=['duration','src_pkts','dst_pkts','proto','label'],encoding_errors='replace')
   df['member']=name;df['original_row']=ii;df.index=pos;parts.append(df);offset+=n
 verify('ton',pd.concat(parts).sort_index(),['duration','src_pkts','dst_pkts'])
if __name__=='__main__':run()
