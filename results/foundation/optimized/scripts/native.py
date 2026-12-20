from pathlib import Path
import io,zipfile,subprocess,hashlib
import numpy as np,pandas as pd
O=Path(__file__).resolve().parents[1];P=O.parent;R=P.parents[1]
H=pd.read_csv(P/'archive_audit/member_integrity.csv').set_index('member')
M=pd.read_csv(P/'archive_audit/selected_network_files.csv')
def run():
 for dataset in ['UNSW-NB15','CIC-IDS2017','ToN-IoT-Network']:
  names={'UNSW-NB15':['unsw_tgt'],'CIC-IDS2017':pd.read_csv(P/'alignment/cohort_verification.csv').cohort.tolist(),'ToN-IoT-Network':['ton']}[dataset]
  tables={k:pd.read_parquet(P/f'alignment/{k}_protocol.parquet') for k in names}
  for t in tables.values():t['native']=pd.Series(index=t.index,dtype='string')
  for r in M[M.dataset==dataset].itertuples():
   member=Path(r.member).name;path=R/'Data_sets'/r.archive
   if dataset=='UNSW-NB15':
    if 'testing' not in member:continue
    raw=subprocess.check_output(['tar','-xOf',str(path),r.member])
   else:
    with zipfile.ZipFile(path) as z:raw=z.read(r.member)
   assert hashlib.sha256(raw).hexdigest()==H.loc[member,'sha256']
   lines=raw.split(b'\n');del raw
   for t in tables.values():
    sel=t.member==member;pos=t.loc[sel,'original_row'].to_numpy()
    sample=b'\n'.join([lines[0]]+[lines[j+1] for j in pos])
    col={'CIC-IDS2017':'Label','UNSW-NB15':'attack_cat','ToN-IoT-Network':'type'}[dataset]
    d=pd.read_csv(io.BytesIO(sample),encoding='cp1252',encoding_errors='replace',usecols=lambda v:v.strip()==col,keep_default_na=False)
    assert len(d)==len(pos)
    t.loc[sel,'native']=d.iloc[:,0].str.strip().to_numpy()
   del lines
  for k,t in tables.items():
   assert t.native.notna().all()
   print(k,t.native.value_counts().head(),flush=True)
   t[['cache_position','native']].to_parquet(O/f'{k}.parquet',index=False)
if __name__=='__main__':run()
