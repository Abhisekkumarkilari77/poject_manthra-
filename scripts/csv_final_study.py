"""Frozen CSV transfer study. Execute once from project root with python -m scripts.csv_final_study."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
import itertools
import json
import warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve,confusion_matrix
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
from src.hybrid.data import ROOT,PAIRS,load,checked,digest
from src.features.scale_free_features import ratios
from scripts.run_proposed_gap1 import metrics

BASE=ROOT/"results/proposed_gaps/gap1_csv"
OUT=ROOT/"results/csv_final_study"
CAPS=(.05,.10)

def features(raw):
    p=np.minimum(raw[:,3].astype(int),3)
    return np.column_stack([np.log1p(raw[:,:3]),ratios(raw[:,1:3])[:,[0,3,4]],
        raw[:,2]==0,raw[:,1]==0,p[:,None]==np.arange(4)]).astype(np.float32)

def audit(raw,x,parts):
    np.testing.assert_array_equal(np.sort(np.concatenate(parts)),np.arange(len(x)))
    for matrix in [raw[:,:3],x]:
        sig=pd.util.hash_pandas_object(pd.DataFrame(matrix),index=False).to_numpy()
        for i,j in itertools.combinations(parts,2):
            if np.intersect1d(sig[i],sig[j]).size:
                raise ValueError("Shared signature across partitions")

def scores(pack,x):
    forest,experts,scale,ae=pack
    base=forest.predict_proba(x)[:,1]
    expert=base.copy()
    for pid,model in experts.items():
        mask=x[:,8+pid]==1
        if mask.any():
            expert[mask]=model.predict_proba(x[mask])[:,1]
    z=scale.transform(x)
    anomaly=np.log1p(((ae.predict(z)-z)**2).mean(1))
    return dict(trees=base[:,None],protocol=expert[:,None],anomaly=anomaly[:,None],
                stacked=np.column_stack([base,expert,anomaly]))

def fit(x,y,seed):
    def train(a,b):
        return ExtraTreesClassifier(n_estimators=32,max_depth=14,min_samples_leaf=6,
            class_weight="balanced",random_state=seed,n_jobs=1).fit(a,b)
    experts={}
    for pid in range(4):
        m=x[:,8+pid]==1
        if np.bincount(y[m].astype(int),minlength=2).min()>=30:
            experts[pid]=train(x[m],y[m])
    rng=np.random.default_rng(seed)
    b=x[y==0]
    b=b[rng.choice(len(b),min(len(b),6000),replace=False)]
    scale=StandardScaler().fit(b)
    z=scale.transform(b)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always",ConvergenceWarning)
        ae=MLPRegressor(hidden_layer_sizes=(6,),max_iter=100,early_stopping=True,
            n_iter_no_change=6,random_state=seed).fit(z+rng.normal(0,.05,z.shape),z)
    return (train(x,y),experts,scale,ae),any(issubclass(w.category,ConvergenceWarning) for w in caught)

def choose(y,p,cap):
    f,r,t=roc_curve(y,p,drop_intermediate=False)
    idx=np.flatnonzero((f<=cap)&np.isfinite(t))
    if not len(idx):
        return float(np.nextafter(p.max(),np.inf))
    return float(t[idx[np.lexsort((-t[idx],f[idx],-r[idx]))[0]]])

def run():
    OUT.mkdir(exist_ok=False)
    candidates=[]
    locks=[]
    for role in ("cic","unsw_src","ton"):
        c=load(role)
        x=features(c.raw)
        y=np.load(checked(role,"labels"))[c.rows]
        for seed in (11,22,42):
            tag=f"{role}_{seed}"
            sp=BASE/(tag+".npz")
            with np.load(sp) as z:
                parts=[z[k] for k in ("train","cal","val","fval")]
            audit(c.raw,x,parts)
            tr,ca,va,unused=parts
            rng=np.random.default_rng(seed)
            fit_ids=rng.choice(tr,min(len(tr),30000),replace=False)
            pack,warn=fit(x[fit_ids],y[fit_ids],seed)
            calib=scores(pack,x[ca])
            valid=scores(pack,x[va])
            heads={}
            options=[]
            for name,a in calib.items():
                head=LogisticRegression(max_iter=500).fit(a,y[ca])
                heads[name]=head
                p=head.predict_proba(valid[name])[:,1]
                for cap in CAPS:
                    t=choose(y[va],p,cap)
                    m=metrics(y[va],p,t)
                    row=dict(source=role,seed=seed,model=name,source_fpr_cap=cap,threshold=t,**m)
                    candidates.append(row)
                    options.append(row)
            artifact=OUT/(tag+".joblib")
            joblib.dump((pack,heads),artifact,compress=1)
            ids=OUT/(tag+"_rows.npz")
            np.savez_compressed(ids,fit=c.rows[fit_ids],cal=c.rows[ca],validation=c.rows[va],reserved=c.rows[unused])
            for cap in CAPS:
                best=max((v for v in options if v["source_fpr_cap"]==cap),
                    key=lambda v:(v["gate_pass"],v["attack_recall"],-v["fpr"],v["roc_auc"]))
                locks.append(dict(source=role,seed=seed,source_fpr_cap=cap,model=best["model"],
                    threshold=best["threshold"],source_pass=bool(best["gate_pass"]),
                    model_sha=digest(artifact),ids_sha=digest(ids),split_sha=digest(sp),
                    ae_limit=warn,fit_rows=len(fit_ids),cal_rows=len(ca),val_rows=len(va)))
            print(tag,flush=True)
    pd.DataFrame(candidates).to_csv(OUT/"source_candidates.csv",index=False)
    lock=OUT/"frozen.json"
    lock.write_text(json.dumps(locks,indent=2,allow_nan=False))
    results=[]
    for target in sorted({t for s,t in PAIRS.values()}):
        c=load(target)
        x=features(c.raw)
        pending=[]
        for exp,(source,tgt) in PAIRS.items():
            if tgt!=target:continue
            for row in json.loads(lock.read_text()):
                if row["source"]!=source:continue
                path=OUT/f"{source}_{row['seed']}.joblib"
                if digest(path)!=row["model_sha"]:raise ValueError("Model changed")
                pack,heads=joblib.load(path)
                name=row["model"]
                p=heads[name].predict_proba(scores(pack,x)[name])[:,1]
                pending.append((row,exp,p))
        y=np.load(checked(target,"labels"))[c.rows]
        for row,exp,p in pending:
            t=row["threshold"]
            tn,fp,fn,tp=confusion_matrix(y,p>=t,labels=[0,1]).ravel()
            path=OUT/f"{exp}_{row['seed']}_{int(row['source_fpr_cap']*100)}.npz"
            np.savez_compressed(path,rows=c.rows,y=y,p=p)
            results.append(dict(**row,experiment=exp,target=target,tn=tn,fp=fp,fn=fn,tp=tp,
                prediction_sha=digest(path),**metrics(y,p,t)))
    df=pd.DataFrame(results)
    df.to_csv(OUT/"transfer.csv",index=False)
    print(len(df),df.gate_pass.sum())

if __name__=="__main__":
    run()
