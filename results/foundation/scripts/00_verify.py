from pathlib import Path
import hashlib,pandas as pd
O=Path(__file__).resolve().parents[1];R=O.parents[1];M=O/'manifests'
a=[]
for name in ['protected_files','model_hashes','notebook_hashes','dataset_hashes']:
 for row in pd.read_csv(M/(name+'.csv')).itertuples():
  p=R/row.file_path
  with p.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
  assert p.stat().st_size==row.file_size
  if len(row.sha256)==64:assert h==row.sha256
  else:
   old=pd.read_csv(R/'results/dataset_audit/archive_integrity.csv')
   assert h in set(old.sha256)
  a.append(dict(manifest=name,file_path=row.file_path,sha256=h,reference='phase0' if len(row.sha256)==64 else 'prior archive audit',verified=True))
  if name=='dataset_hashes':print(p.name,flush=True)
pd.DataFrame(a).to_csv(M/'verified_hashes.csv',index=False)
