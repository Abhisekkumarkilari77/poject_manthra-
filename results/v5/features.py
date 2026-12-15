"""Generate F11 without new joins. Audit the alternative CIC export separately."""
import numpy as np
import pandas as pd
import yaml
from .base import (V3,OUT,CACHE,MAN,F6,F11,inventory,load,check,digest,table,save,atomic,
                  sha,signature,token,stamp,intact)
from .inventory import matrix
from src.data.feature_mapping import harmonise,load_mapping

def extended(x):
    check(list(x.columns)==F6,"Feature order")
    normalized={"common_features":{c:{"columns":{"base":c}} for c in F6[:3]}}
    f=harmonise(x,"base",normalized,F6[:3],feature_set="extended")
    check(list(f)==F11 and np.array_equal(f[F6].to_numpy(),x.to_numpy(),equal_nan=True),"Inconsistent derived measurements")
    check(not np.isinf(f.to_numpy()).any(),"Nonfinite extended values")
    return f
def feature_path(sd):
    return CACHE/"matrices"/(sd+"_11.npy")
def data(sd,feature_set):
    return matrix(sd) if feature_set=="F6" else np.load(feature_path(sd),mmap_mode="r")
def build():
    mapping=yaml.safe_load(load(OUT/"feature_mapping_v5.yaml"))
    check(mapping["F6"]+mapping["F11_append"]==F11,"Schema mismatch")
    base=load_mapping(V3/"gap1/feature_mapping_v3.yaml")
    contract=[];quality=[]
    for i,c in enumerate(F11):
        contract.append(dict(position=i,feature=c,representation="F6+F11" if i<6 else "F11",
           formula=base["derived"].get(c,"measured"),unit=base["common_features"].get(c,base["derived_metadata"].get(c,{})).get("unit","fraction")))
    inv=inventory()
    for sd in sorted(set(inv.source_digest)|set(inv.target_digest)):
        raw=matrix(sd)
        df=extended(pd.DataFrame(raw,columns=F6))
        with atomic(feature_path(sd)) as t,t.open("wb") as f:np.save(f,df.to_numpy())
        for k in F11:
            x=df[k]
            quality.append(dict(cohort=sd,feature=k,n=len(x),missing=x.isna().sum(),distinct=x.nunique(),
                            minimum=x.min(),maximum=x.max(),zero=(x==0).sum(),hash=digest(x)))
    table("feature_contract",contract);table("feature_quality",quality)
    print("F6 identities and F11 checked for",len(quality)//11,"cohorts",flush=True)
def run():
    build()
    from .alignment import audit
    audit()
