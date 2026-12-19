from pathlib import Path
import os,sys,hashlib,json
O=Path(__file__).resolve().parents[1]
R=O.parents[1]
os.chdir(R)
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
os.environ['JOBLIB_MULTIPROCESSING']='0'
sys.path.insert(0,str(R/'results/v3/within_domain/optimized_v2/vendor'))
import pandas as pd,numpy as np
I=pd.read_csv('results/v4/reassessment/tables/run_inventory.csv')
C=Path('results/v5/cache')
F=pd.read_csv('results/v5/tables/feature_contract.csv').feature.tolist()
def save(path,x):
 p=O/(path+'.csv');p.parent.mkdir(exist_ok=True,parents=True);pd.DataFrame(x).to_csv(p,index=False)
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def mat(d):return np.load(C/'matrices'/f'{d}_11.npy')
def split(r):return dict(np.load(C/'splits'/f'{r.source_digest[:16]}_s{r.seed}.npz'))
def old(r):return Path(f'results/v4/reassessment/cache/{r.experiment}_s{r.seed}.npz')
def ids(r):return dict(experiment=r.experiment,seed=r.seed)
def ratio(a,b):return a/b if b else np.nan
def ece(y,p):
 i=np.minimum((p*10).astype(int),9)
 return abs(np.bincount(i,weights=p-y)).sum()/len(p)
def metric(y,p,h=None,full=True):
 h=p>=.5 if h is None else h.astype(bool)
 tn,fp,fn,tp=np.bincount(y.astype(int)*2+h,minlength=4).astype(float)
 t=ratio(tp,tp+fn);f=ratio(fp,fp+tn)
 a=ratio(2*tp,2*tp+fp+fn)
 d=dict(tn=tn,fp=fp,fn=fn,tp=tp,accuracy=ratio(tp+tn,len(y)),balanced=(1+t-f)/2,recall=t,fpr=f,fnr=1-t,precision=ratio(tp,tp+fp),f1=a,macro_f1=(a+ratio(2*tn,2*tn+fp+fn))/2,mcc=ratio(tp*tn-fp*fn,np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))))
 if full:
  from sklearn.metrics import roc_auc_score,average_precision_score
  d.update(auc=roc_auc_score(y,p),ap=average_precision_score(y,p),ece=ece(y,p))
 return d
def snap():return {str(p):sha(p) for p in Path('results/v6').rglob('*') if p.is_file()}
if __name__=='__main__':
 assert set(zip(I.experiment,I.seed))=={('E'+str(i),s) for i in range(1,7) for s in [11,22,42]} and len(I)==18
 (O/'manifests').mkdir(exist_ok=True)
 (O/'manifests/v6.json').write_text(json.dumps(snap()))
 b=[];a=[];q=[];v=[]
 for d in set(I.source_digest)|set(I.target_digest):
  x=mat(d);assert np.allclose(x[:,:6],np.load(C/'matrices'/f'{d}.npy'),equal_nan=True)
  pdx=pd.DataFrame(x,columns=F)
  a.extend(pdx.describe().T.assign(dataset=d,missing=pdx.isna().sum(),constant=pdx.nunique()<=1).rename_axis('feature').reset_index().to_dict('records'))
  save('baseline/correlation_'+d[:8],pdx.corr().reset_index())
 for r in I.itertuples():
  z=dict(np.load(old(r)));s=split(r);x=mat(r.target_digest)
  assert sha(old(r))==r.cache_sha256 and sha(r.model_path)==r.model_sha256 and r.leakage_passed
  assert len(x)==len(z['target_y'])==r.target_rows and len(s['y'])==r.source_rows
  assert hashlib.sha256(x[:,:6].copy().tobytes()).hexdigest()==r.feature_digest
  parts=[s[k] for k in ['train','calibration','selection','final_validation']]
  assert np.array_equal(np.sort(np.concatenate(parts)),np.arange(r.source_rows))
  assert sum(len(np.unique(s['group'][i])) for i in parts)==len(np.unique(s['group']))
  m=metric(z['target_y'],z['target_p'],z['target_label'])
  assert np.isclose(m['accuracy'],r.accuracy)
  b.append(ids(r)|m);q.append(ids(r)|pd.Series(z['target_R']).describe().to_dict())
  v.append(ids(r)|dict(model_hash_ok=True,cache_hash_ok=True,target_hash_ok=True,group_disjoint=True,split_sha=sha(C/'splits'/f'{r.source_digest[:16]}_s{r.seed}.npz')))
 save('baseline/model_inventory',I.drop(columns=['within','control_path','control_id']))
 for k,t in zip(['baseline_metrics','baseline_risk_analysis','feature_audit','dataset_integrity'],[b,q,a,v]):save('baseline/'+k,t)
 save('baseline/directions',pd.DataFrame(b).groupby('experiment').mean().reset_index())
 save('baseline/exclusions',pd.read_csv('results/v5/tables/feature_exclusions.csv'))
 print('Verified',len(b))
