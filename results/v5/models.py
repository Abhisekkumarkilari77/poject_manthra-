"""One fit per full source identity with deterministic, bounded parallelism."""
from .base import (ROOT,OUT,MAN,D,P,F6,F11,ALL,check,save,js,sha,signature,token,atomic,arrays,sets,signals,
                   stamp,intact,sid,uid)
from .inventory import split_file,ready
from .features import data,feature_path
from .calibration import require_parity
from src.data.preprocessing import make_preprocessor
from src.models.calibration import ProbCalibrator
from src.utils.leakage import DataSplit
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier,HistGradientBoostingClassifier
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from threadpoolctl import threadpool_limits

def arm_id(arm):
    return "R0" if arm=="R1" else arm
def folder(r,arm):
    return OUT/"runs"/sha(OUT/"protocol.yaml")[:12]/r.source_digest[:20]/str(r.seed)/arm_id(arm)
def eval_dir(r,arm):
    return OUT/"evaluations"/(sid(r)+"_"+arm)/r.target_digest[:20]
def identity(cohort,arm):
    r=cohort[0]
    fs=D["planned_arms"][arm_id(arm)]["features"]
    checks=[sha(feature_path(sd)) for sd in [r.source_digest]+[v.target_digest for v in cohort]] if fs=="F11" else []
    return token(signature("models","features","inventory"),sha(OUT/"feature_mapping_v5.yaml"),
                 r.source_digest,sha(split_file(r)),r.seed,arm_id(arm),r.model_sha256,checks,
                 [(v.feature_digest,v.cache_sha256) for v in cohort])
def check_model(cohort,arm):
    dest=folder(cohort[0],arm)
    check(intact(dest/"complete.json",identity(cohort,arm)),f"Missing or changed model {dest}")
    return dest
def scores(r,arm,part):
    if part=="target":
        if arm_id(arm)=="R0":return signals(r,"target")["p"]
        file=eval_dir(r,arm)/"probabilities.npy"
        return np.load(file,mmap_mode="r")
    with np.load(folder(r,arm)/"scores.npz") as z:return z[part]
def unique_rows(x):
    # Byte-equality preserves every value including NaN representations.
    y=np.ascontiguousarray(x)
    _,i,inv=np.unique(y.view(np.dtype((np.void,y.dtype.itemsize*y.shape[1]))).ravel(),return_index=True,return_inverse=True)
    return i,inv.ravel()
def train(source,seed,arm,idx,y):
    tr=idx["train"];cal=idx["calibration"]
    names=F11 if source.shape[1]==11 else F6
    pre=make_preprocessor(names,[])
    df=pd.DataFrame(source[tr],columns=names)
    x=pre.fit_transform(df)
    if arm=="R2":
        model=RandomForestClassifier(random_state=seed,**D["frozen_forest"])
        model.fit(x,y[tr])
    else:
        pars=dict(D["balanced_hgb"]);pars.pop("weighting")
        model=HistGradientBoostingClassifier(random_state=seed,**pars)
        prevalence=float(y[tr].mean())
        check(0<prevalence<1,"Missing training class")
        model.fit(x,y[tr],sample_weight=np.where(y[tr]==1,.5/prevalence,.5/(1-prevalence)))
    raw=pd.DataFrame(source[cal],columns=names)
    cx=pre.transform(raw)
    split=DataSplit("cal","source_calibration",cx,y[cal],raw)
    pc=ProbCalibrator("isotonic").fit(model.predict_proba(cx)[:,1],y[cal],split)
    return pre,model,pc
def predict(bundle,raw):
    pre,model,pc=bundle
    i,inv=unique_rows(raw)
    x=pre.transform(pd.DataFrame(raw[i],columns=F6 if raw.shape[1]==6 else F11))
    p=pc.predict(model.predict_proba(x)[:,1])[inv]
    check(np.isfinite(p).all() and len(p)==len(raw),"Probability failure")
    return p
def fit_one(task):
    cohort,arm=task
    r=cohort[0]
    dest=folder(r,arm);identity_hash=identity(cohort,arm)
    if intact(dest/"complete.json",identity_hash):
        return "reused"
    xset=D["planned_arms"][arm]["features"]
    source=data(r.source_digest,xset)
    files=[]
    with np.load(split_file(r)) as idx:
        if arm=="R0":
            model_dir=(ROOT/r.model_path).parent
            bundle=tuple(joblib.load(model_dir/(key+".joblib")) for key in ("preprocessor","rf","calibrator"))
            check(len(bundle[1].estimators_)==200,"Tree count")
            sel=signals(r,"selection")["p"]
            np.testing.assert_allclose(predict(bundle,source[idx["selection"]]),sel,atol=1e-10,rtol=0)
            files.extend([model_dir/(key+".joblib") for key in ("preprocessor","rf","calibrator")])
        else:
            bundle=train(source,r.seed,arm,idx,idx["y"])
            sel=predict(bundle,source[idx["selection"]])
            model_file=dest/"bundle.joblib"
            with atomic(model_file) as tmp:joblib.dump(bundle,tmp,compress=1)
            files.append(model_file)
            for v in cohort:
                path=eval_dir(v,arm)/"probabilities.npy"
                pred=predict(bundle,data(v.target_digest,xset))
                with atomic(path) as tmp,tmp.open("wb") as stream:np.save(stream,pred)
                files.append(path)
        holdout=predict(bundle,source[idx["final_validation"]])
        path=dest/"scores.npz"
        arrays(path,selection=sel,final_validation=holdout)
        files.append(path)
    save(dest/"identity.json",dict(arm=arm,features=xset,seed=r.seed,source=r.source_digest,split=sha(split_file(r)),
                                    runs=[uid(v) for v in cohort],targets=[v.target_digest for v in cohort],
                                    identity=identity_hash))
    stamp(dest/"complete.json",identity_hash,files+[dest/"identity.json"])
    print("Ready",sid(r),arm,flush=True)
    return "completed"
def ordered():
    return sorted(sets(),key=lambda g: (g[0].source!="unsw",g[0].experiment,g[0].seed))
def run(arms,workers):
    require_parity();ready()
    wanted=list(dict.fromkeys(map(arm_id,arms)))
    jobs=[(group,arm) for arm in wanted for group in ordered()]
    limit=min(workers,P["execution"]["max_workers"])
    check(limit>0,"Positive worker count required")
    try:
        import psutil
        limit=min(limit,max(1,int(psutil.virtual_memory().available/900_000_000)))
    except ImportError:
        limit=min(limit,2)
    with threadpool_limits(limits=1),ThreadPoolExecutor(max_workers=limit) as pool:
        result=list(pool.map(fit_one,jobs))
    print("Model tasks",len(jobs),"workers",limit,"reused",result.count("reused"),flush=True)
