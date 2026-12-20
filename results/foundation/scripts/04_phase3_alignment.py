from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
import numpy as np,pandas as pd
O=Path(__file__).resolve().parents[1];D=O.parents[1]/'Data_sets'
A=O/'alignment';A.mkdir(exist_ok=True)
def scan(z,name,alt):
 with z.open(name) as f:
  h=[v.strip() for v in f.readline().strip().split(b',')]
  if alt:
   assert h[5]==b'Protocol'
   h=[h[4]]+h[7:]
  assert len(h)==79 and h[-1]==b'Label'
 result=[];empty=0;start=0
 with z.open(name) as f:
  for df in pd.read_csv(f,header=0,names=range(85 if alt else 79),chunksize=25000,encoding='latin1',low_memory=False):
   blank=df.isna().all(axis=1);empty+=int(blank.sum());df=df[~blank]
   if not len(df):continue
   vals=df.iloc[:,[4]+list(range(7,84)) if alt else range(78)].to_numpy(dtype='<f8',copy=True)
   # Keep full numeric rows on disk for pointwise validation of the candidate mapping.
   vals[np.isnan(vals)]=np.nan;vals[vals==0]=0
   with open(A/f'work{int(alt)}.bin','wb' if start==0 else 'ab') as out:vals.tofile(out)
   start+=len(df)
   # Conservative key based on shared fields, excluding precision-sensitive means on Monday.
   cols=[0,1,2,3,4,5,6,7,10,11,18,19,20,23,24,25,28,29,30,31,32,33,34,35,38,39,45,46,47,48,49,50,51,52,62,63,64,65,66,67,68,69]
   if 'Monday' in name:cols.remove(52)  # Average Packet Size is rounded differently
   else:cols=sorted(set(cols)-{38,39}|{36,37,40,41})
   keys=[sha256(row).digest() for row in np.ascontiguousarray(vals[:,cols])]
   result.append(pd.DataFrame(dict(key=keys,label=df.iloc[:,-1].astype(str).values,proto=pd.to_numeric(df.iloc[:,5],errors='coerce').fillna(-1).values if alt else -1)))
 return h,pd.concat(result,ignore_index=True),empty
def main(only_monday=False):
 rows=[];freq=[];headers=[]
 with ZipFile(D/'CIC-IDS2017.zip') as a,ZipFile(D/'GeneratedLabelledFlows.zip') as b:
  right={Path(m).name:m for m in b.namelist()}
  for member in sorted((m for m in a.namelist() if m.endswith('.csv')),key=lambda m:('Monday' not in m,'Thursday' not in m)):
   name=Path(member).name
   if only_monday and 'Monday' not in name:continue
   h,x,emptyx=scan(a,member,False);g,y,emptyy=scan(b,right[name],True)
   assert h==g,(name,[(u,v) for u,v in zip(h,g) if u!=v])
   headers.extend(dict(member=name,position=i,column=v.decode(),used=i!=78) for i,v in enumerate(h))
   l=x.groupby('key',sort=False).size()
   p=y.groupby('key',sort=False).proto.agg(['min','max','size'])
   j=p.reindex(x.key).reset_index(drop=True)
   same=j['size'].eq(x.key.map(l));conflict=j['min'].ne(j['max'])&j['min'].notna()
   ok=same&~conflict&j['min'].between(0,255)
   assert not emptyx
   # Match occurrences in order within each group, rejecting any numeric discrepancy.
   mapping=y.assign(occ=y.groupby('key',sort=False).cumcount(),pos=np.arange(len(y))).set_index(['key','occ']).pos
   target=pd.MultiIndex.from_arrays([x.key,x.groupby('key',sort=False).cumcount()])
   ix=mapping.reindex(target).fillna(-1).to_numpy(int)
   left=np.memmap(A/'work0.bin',dtype='<f8',mode='r',shape=(len(x),78))
   rightrows=np.memmap(A/'work1.bin',dtype='<f8',mode='r',shape=(len(y),78))
   valid=np.zeros(len(x),bool);exact=valid.copy()
   for start in range(0,len(x),10000):
    sl=slice(start,start+10000);u=left[sl];v=rightrows[ix[sl]]
    valid[sl]=np.isclose(u,v,rtol=1e-8,atol=0,equal_nan=True).all(1)
    exact[sl]=np.isclose(u,v,rtol=0,atol=0,equal_nan=True).all(1)
   del left,rightrows,u,v
   ok &= valid & (ix>=0)
   n=min(len(x),len(y));pos=x.key[:n].eq(y.key[:n]).sum()
   out=pd.DataFrame(dict(original_row=np.arange(len(x)),alternate_nonempty_row=np.where(ok,ix,-1),exact=exact,protocol=j['min'].where(ok).astype('Int16'),status=np.select([conflict,j['min'].isna(),~same,ok&j['size'].gt(1),ok],['conflict','unmatched','count_difference','consistent_duplicate','unique'],default='numeric_or_protocol_failure')))
   out.to_parquet(A/(name+'.parquet'),index=False)
   rows.append(dict(member=name,original=len(x),empty_padding=emptyy,exact_accepted=(ok&exact).sum(),alternate=len(y),ordered_equal=pos,missing=j['min'].isna().sum(),extra_alternate=(~y.key.isin(l.index)).sum(),count_mismatch=(~same&j['min'].notna()).sum(),conflicting=conflict.sum(),accepted=ok.sum(),coverage=ok.mean()))
   freq.extend(dict(member=name,label=k[0],status=k[1],protocol=k[2],rows=v) for k,v in out.groupby([x.label,'status','protocol'],dropna=False).size().items())
   print(rows[-1],flush=True)
   pd.DataFrame(rows).to_csv(A/'row_fingerprint_audit.csv',index=False)
   pd.DataFrame(freq).to_csv(A/'protocol_coverage.csv',index=False)
   pd.DataFrame(headers).to_csv(A/'cic_header_mapping.csv',index=False)
   for side in [0,1]:(A/f'work{side}.bin').unlink()
if __name__=='__main__':
 import sys
 if '--monday' in sys.argv:
  A=A/'monday_recheck';A.mkdir(exist_ok=True)
 main('--monday' in sys.argv)



