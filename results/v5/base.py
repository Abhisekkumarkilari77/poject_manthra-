"""Paths, safe writes and content-addressed checkpoints for V5."""
import os, sys, hashlib, json, tempfile, platform, importlib.metadata
from pathlib import Path
from contextlib import contextmanager
from functools import lru_cache
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
V4=ROOT/"results/v4/reassessment"
V3=ROOT/"results/v3"
CACHE=OUT/"cache"
MAN=OUT/"manifests"
T=OUT/"tables"
FIG=OUT/"figures"
for var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"
os.environ["JOBLIB_MULTIPROCESSING"]="0"
os.environ["MPLCONFIGDIR"]=str(CACHE/"matplotlib")
import numpy as np
import pandas as pd
import yaml
P=yaml.safe_load((OUT/"protocol.yaml").read_text(encoding="utf8"))
D=P["development"]
F6=D["feature_sets"]["F6"]
F11=F6+D["feature_sets"]["F11_append"]
LEVELS=D["referral"]["levels_percent"]
KEY=["experiment","seed"]
ALL=list(D["planned_arms"])
VARS=("selection","target")
def check(test,msg):
    if not test: raise ValueError(msg)
def sha(f):
    with Path(f).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()
def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def token(*args):
    return hashlib.sha256(json.dumps(args,sort_keys=True,default=str).encode()).hexdigest()
def load(f):
    return Path(f).read_text(encoding="utf-8-sig")
def js(f):
    return json.loads(load(f))
def as_json(v):
    if isinstance(v,np.generic): return v.item()
    if isinstance(v,Path): return v.as_posix()
    raise TypeError(type(v))
@contextmanager
def atomic(file):
    file.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=file.parent,suffix=".tmp")
    os.close(fd)
    try:
        yield Path(tmp)
        os.replace(tmp,file)
    finally:
        Path(tmp).unlink(missing_ok=True)
def save(file,data):
    with atomic(file) as tmp:
        tmp.write_text(json.dumps(data,default=as_json,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf8")
def arrays(file,**d):
    with atomic(file) as tmp, tmp.open("wb") as f:
        np.savez_compressed(f,**d)
def table(name,records):
    df=pd.DataFrame(records)
    with atomic(T/(name+".csv")) as tmp:
        df.to_csv(tmp,index=False,lineterminator="\n")
    return df
def read(name,where=T):
    return pd.read_csv(where/(name+".csv"))
def unique(df,keys):
    check(not df.duplicated(keys).any(),f"Duplicate {keys}")
    return df.set_index(keys).sort_index()
def inventory():
    d=read("run_inventory",V4/"tables")
    check(set(unique(d,KEY).index)=={(e,s) for e in D["directions"] for s in D["seeds"]},"18 inputs required")
    return d
def sets():
    return [list(g.itertuples(index=False)) for _,g in inventory().groupby(["source_digest","seed"],sort=False)]
def uid(r):
    return f"{r.experiment}_s{r.seed}"
def sid(r):
    return f"{r.source_digest[:16]}_s{r.seed}"
def saved(r):
    f=V4/"cache"/(uid(r)+".npz")
    check(sha(f)==r.cache_sha256,f"Invalid V4 score cache {f}")
    return f
def signals(r,part,labels=False):
    with np.load(saved(r)) as z:
        ks=["p","D","V","U","hard_invalid","group"]+(["y"] if labels else [])
        return {k:z[part+"_"+k] for k in ks}
def target_y(r):
    with np.load(saved(r)) as z: return z["target_y"]
def hashes(paths):
    return {f.relative_to(ROOT).as_posix():sha(f) for f in sorted(paths)}
def env():
    return dict(python=platform.python_version(),**{k:importlib.metadata.version(k) for k in
            ("numpy","scipy","pandas","joblib","scikit-learn","pyarrow")})
def stamp(path,identity,files):
    save(path,dict(identity=identity,files=hashes(files)))
def intact(path,identity):
    try:
        meta=js(path)
        return bool(meta["files"]) and meta["identity"]==identity and all(sha(ROOT/f)==h for f,h in meta["files"].items())
    except (OSError,KeyError,ValueError,TypeError):
        return False
@lru_cache(None)
def signature(*scripts):
    return token(sha(OUT/"protocol.yaml"),sha(OUT/"base.py"),env(),
                 hashes([OUT/(s+".py") for s in scripts]),sha(V4/"manifests/verification.json"))
def group_hash(x,rounded=True):
    return pd.util.hash_pandas_object(x.astype(float).round(6) if rounded else x,index=False).to_numpy(np.uint64)
def baseline_keys(ids,dataset,seed):
    salt=f"QACS-IDS/gap3/v3/tie_s{seed}/{dataset}/".encode()
    return np.fromiter((int.from_bytes(hashlib.sha256(salt+str(i).encode()).digest()[:8],"big") for i in ids),np.uint64,len(ids))
def tie_keys(ids,cohort,seed,salt):
    key=hashlib.sha256(f"{cohort}/{seed}/{salt}".encode()).digest()
    x=np.asarray(ids,dtype=np.uint64)^np.uint64(int.from_bytes(key[:8],"little"))
    x=(x^(x>>30))*np.uint64(0xbf58476d1ce4e5b9)
    x=(x^(x>>27))*np.uint64(0x94d049bb133111eb)
    return x^(x>>31)
def rank(score,hard,ties):
    pool=np.flatnonzero(~hard&np.isfinite(score))
    return pool[np.lexsort((ties[pool],score[pool]))]
def accept(order,n,level):
    k=n*level//100
    if k<1 or k>len(order):return None
    a=np.zeros(n,bool); a[order[:k]]=True
    return a
def rates(y,pred,mask):
    if mask is None:return dict(reason="insufficient_eligible",coverage=np.nan,selective_risk=np.nan,fpr_accepted=np.nan)
    y=np.asarray(y,bool); pred=np.asarray(pred,bool)
    check(mask.dtype==bool and mask.shape==pred.shape==y.shape,"Row shape")
    n=len(y); a=int(mask.sum()); attacks=int(y.sum())
    tp=int((mask&pred&y).sum()); fp=int((mask&pred&~y).sum()); fn=int((mask&~pred&y).sum())
    reviewed=int((~mask&y).sum()); removed=int((~mask&pred&y).sum())
    check(tp+fn+reviewed==attacks,"Attack identity")
    reasons=[]
    def div(num,den,label):
        if den:return num/den
        reasons.append(label);return np.nan
    return dict(n_total=n,n_accepted=a,n_inspect=n-a,coverage=a/n,tp_accepted=tp,fp_accepted=fp,fn_accepted=fn,
        total_attacks=attacks,inspected_attacks=reviewed,detected_then_referred=removed,accepted_benign=a-tp-fn,
        selective_risk=div(fp+fn,a,"zero_accepted"),fpr_accepted=div(fp,a-tp-fn,"zero_accepted_benign"),
        accepted_attack_recall=div(tp,tp+fn,"zero_accepted_attacks"),overall_auto_attack_recall=div(tp,attacks,"zero_attacks"),
        overall_auto_fpr=div(fp,n-attacks,"zero_benign"),attack_inspection_rate=div(reviewed,attacks,"zero_attacks"),
        attack_escape_rate=div(fn,attacks,"zero_attacks"),referral_of_correct_detections=div(removed,tp+removed,"zero_detections"),
        alerts_per_1000=1000*(tp+fp)/n,reviews_per_1000=1000*(n-a)/n,reason="|".join(dict.fromkeys(reasons)) or "defined")
