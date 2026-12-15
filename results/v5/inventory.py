"""Verify the frozen release and reconstruct each unique source partition once."""
from .base import (ROOT,V4,V3,OUT,D,CACHE,MAN,F6,KEY,arrays,save,table,js,sha,check,hashes,digest,group_hash,
                   read,unique,sets,uid,sid,signals,env,signature,token,stamp,intact)
import numpy as np
import pandas as pd
from src.evaluation.cohort_evidence import sample_digest
from src.data.preprocessing import build_source_four_way

PARTS=("train","calibration","selection","final_validation")
def snapshot():
    files=[p for folder in ("src","scripts","configs","docs","models","tests") for p in (ROOT/folder).rglob("*")
           if p.is_file() and "__pycache__" not in p.parts]
    return hashes(files)
def validate_inputs():
    ref=js(V4/"manifests/verification.json")
    check(ref["status"]=="verified","Missing V4 verification")
    for f,h in ref["sha256"].items():check(sha(V4/f)==h,f"V4 changed {f}")
    info=js(V4/"manifests/inputs.json")
    check(snapshot()=={p:v["sha256"] for p,v in info["protected"].items()},"Protected files changed")
    for p,h in info["files"].items(): check(sha(ROOT/p)==h,f"Changed input {p}")
    return dict(v4=sha(V4/"manifests/verification.json"),v4_files=len(ref["sha256"]),
                protected=len(info["protected"]),input_files=len(info["files"]),versions=env())
def matrix_file(sd):
    return CACHE/"matrices"/(sd+".npy")
def split_file(r):
    return CACHE/"splits"/(sid(r)+".npz")
def matrix(sd):
    return np.load(matrix_file(sd),mmap_mode="r")
def raw(r,source):
    if r.origin=="sealed":
        with np.load((ROOT/r.model_path).parents[1]/"evaluation_inputs.npz") as z:
            tag="source" if source else "target"
            return pd.DataFrame(z[tag],columns=z["columns"].tolist()),z[tag+"_labels"]
    ds=r.source if source else r.target
    if ds=="unsw":ds="unsw_src" if source else "unsw_tgt"
    cache=V3/"gap1/cache"
    return pd.read_parquet(cache/(ds+".parquet"))[F6],np.load(cache/(ds+"_y.npy"))
def indices(r,x,y):
    if r.origin=="sealed":
        folder=(ROOT/r.model_path).parents[1]/"processed"
        return {name:np.load(next(folder.glob("*_4way_"+suffix+"_idx.npy")))
                for name,suffix in zip(PARTS,("train","cal","sel","fval"))}
    _,*parts=build_source_four_way(x,y,F6,[],seed=r.seed)
    groups=group_hash(x,False)
    return {name:np.flatnonzero(np.isin(groups,group_hash(s.raw,False))) for name,s in zip(PARTS,parts)}
def check_split(x,y,idx):
    check(np.array_equal(np.sort(np.concatenate([idx[k] for k in PARTS])),np.arange(len(x))),"Missing or duplicated positions")
    g=group_hash(x,False)
    check(len(np.unique(g))==sum(len(np.unique(g[idx[k]])) for k in PARTS),"Duplicate group crossed source partitions")
    check(len(x)==len(y) and set(y)=={0,1},"Invalid source labels")
def run():
    print("Checking V4 release and source files",flush=True)
    pre=validate_inputs()
    records=[];checks=[];files=[];seen=set()
    splits=unique(read("split_checks",V4/"tables"),KEY+["partition"])
    from .base import atomic
    for cohort in sets():
        r=cohort[0]
        print("Source",sid(r),flush=True)
        x,y=raw(r,True)
        check(list(x.columns)==F6 and sample_digest(x,y)==r.source_digest,"Source digest")
        idx=indices(r,x,y)
        check_split(x,y,idx)
        path=split_file(r)
        arrays(path,**idx,y=y,group=group_hash(x))
        files.append(path)
        for row in cohort:
            k=uid(row)
            check([row.source,row.target]==D["directions"][row.experiment] and row.model_sha256==r.model_sha256
                  and row.threshold==r.threshold and row.leakage_passed,"Identity "+k)
            check(sha(ROOT/row.model_path)==row.model_sha256 and row.features.split("|")==F6,"Model/feature "+k)
            tx,ty=raw(row,False)
            check(sample_digest(tx,ty)==row.target_digest and digest(tx.to_numpy())==row.feature_digest,"Target "+k)
            for sd,frame in ((r.source_digest,x),(row.target_digest,tx)):
                if sd not in seen:
                    dest=matrix_file(sd)
                    with atomic(dest) as tmp,tmp.open("wb") as stream:np.save(stream,frame.to_numpy())
                    seen.add(sd);files.append(dest)
            for part in (*PARTS,"target"):
                pos=idx[part] if part!="target" else np.arange(len(ty))
                f,l=(x,y) if part!="target" else (tx,ty)
                group=group_hash(f.iloc[pos])
                old=splits.loc[(row.experiment,row.seed,part)]
                check((digest(pos),digest(group),digest(l[pos]))==(old.row_hash,old.group_hash,old.label_hash),f"Split mismatch {k} {part}")
                checks.append(dict(run=k,role=old.role,rows=len(pos),position_hash=old.row_hash,
                                   label_hash=old.label_hash,group_hash=old.group_hash,verified=True))
                if part in ("selection","target"):
                    d=signals(row,part,True)
                    check(np.array_equal(l[pos],d["y"]) and np.array_equal(group,d["group"]),"Cache "+k)
                    if part=="selection":
                        fp=token(*[digest(v) for v in d.values()])
                        if row is r:source_fp=fp
                        check(source_fp==fp,"Incompatible scores sharing a source")
            records.append(dict(run=k,training_key=sid(row),source=row.source_digest,seed=row.seed,
                target=row.target_digest,model=row.model_sha256,selection_hash=source_fp,split_hash=sha(path),
                cache_hash=row.cache_sha256,feature_digest=row.feature_digest))
    check(len(records)==18 and len(sets())==12,"Run set")
    table("input_inventory",records);table("split_checks",checks)
    save(MAN/"inputs.json",dict(pre,inventory_signature=signature("inventory"),records=records,files=hashes(files)))
def ready():
    m=js(MAN/"inputs.json")
    check(m["inventory_signature"]==signature("inventory"),"Run inventory first")
    for f,h in m["files"].items():check(sha(ROOT/f)==h,f"Changed staged input {f}")
    for cohort in sets():
        for r in cohort:check(sha(ROOT/r.model_path)==r.model_sha256,"Changed forest")
