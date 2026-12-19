from pathlib import Path
import os,sys,json
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v]='2'
O=Path(__file__).resolve().parents[1]
R=O.parents[3]
sys.path[:0]=[str(O/'vendor'),str(R)]
import numpy as np,pandas as pd,joblib
from src.data.feature_mapping import harmonise,load_mapping,make_labels,resolve_common_features
from src.data.preprocessing import build_source_four_way
V=R/'results/v3/gap1'
T=O/'tables'
for folder in ['models','tables','figures','manifests','optimization','reports','configs']:
    (O/folder).mkdir(exist_ok=True)
def raw(k):
    d=pd.read_parquet(O/f'{k}.parquet')
    m=load_mapping(V/'feature_mapping_v3.yaml')
    ds=k.split('_')[0]
    base=pd.read_parquet(V/f'cache/{k}.parquet')
    y=np.load(V/f'cache/{k}_y.npy').astype(int)
    np.testing.assert_array_equal(y,make_labels(d,ds,m))
    z=harmonise(d,ds,m,resolve_common_features(m,['cic','unsw','ton']))
    np.testing.assert_allclose(z[base.columns],base,equal_nan=True)
    drop='id dur spkts dpkts rate stcpb dtcpb label attack_cat duration src_pkts dst_pkts Label'.split()+['Flow Duration','Total Fwd Packets','Total Backward Packets','Flow Packets/s','Fwd Header Length.1']
    extra=d.drop(columns=drop,errors='ignore').filter(regex='^(?!__)')
    return base,y,extra
def dataset(ds,seed):
    base,y,e=raw('unsw_src' if ds=='unsw' else ds)
    groups=pd.util.hash_pandas_object(base,index=False).values
    _,*parts=build_source_four_way(base.assign(row=np.arange(len(y))),y,list(base),[],seed=seed,groups=groups)
    tr,cal,val,te=[s.raw.row.to_numpy() for s in parts]
    if ds=='unsw':
        z,yt,et=raw('unsw_tgt')
        te=np.arange(len(yt))+len(y)
        base=pd.concat([base,z],ignore_index=True)
        e=pd.concat([e,et],ignore_index=True)
        y=np.r_[y,yt]
    original=pd.read_csv(O.parent/'manifests/leakage_within.csv')
    row=original.query('dataset==@name and seed==@seed',local_dict={'name':'WITHIN_'+ds.upper(),'seed':seed}).iloc[0]
    assert [len(a) for a in (tr,cal,val,te)]==row[['train_rows','cal_rows','val_rows','test_rows']].tolist()
    cats={}
    for col in e.select_dtypes(exclude='number'):
        cats[col]=e[col].iloc[tr].value_counts().head(128).index.tolist()
        e[col]=pd.Categorical(e[col],categories=cats[col]).codes
    x=pd.concat([base,e],axis=1).astype('float32').replace([np.inf,-np.inf],np.nan)
    x=x.loc[:,(x.iloc[tr].nunique()>1)|x.columns.isin(base.columns)]
    med=x.iloc[tr].median().fillna(0)
    x=x.fillna(med)
    key=f'{ds}_{seed}'
    np.savez(O/f'manifests/{key}.npz',train=tr,cal=cal,val=val,test=te)
    (O/f'configs/{key}.json').write_text(json.dumps(dict(categories=cats,median=med.to_dict(),columns=list(x))))
    return x.to_numpy(copy=True),y,tr,cal,val,te,list(x),med.iloc[0]
if __name__=='__main__':
    for ds in sys.argv[1:]:
        x,y,tr,c,v,t,n,m=dataset(ds,11)
        print(ds,x.shape,n[:6],len(t),flush=True)
