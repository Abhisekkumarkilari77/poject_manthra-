"""Compare alternate CIC members by original position without using labels or addresses."""
from pathlib import Path
from zipfile import ZipFile
from collections import Counter
import hashlib, csv
import numpy as np
import pandas as pd
from .base import ROOT,V3,MAN,CACHE,inventory,load,table,check,save,sha,digest,token,stamp,intact,signature,arrays
from .inventory import matrix

def header(z,member):
    with z.open(member) as stream:
        return [c.strip() for c in next(csv.reader([stream.readline().decode("utf-8-sig")]))]
def members(z):
    names=[m for m in z.namelist() if m.lower().endswith(".csv")]
    by_name={Path(m).name:m for m in names}
    check(len(names)==len(by_name)==8,"Missing or ambiguous member")
    return by_name
def rows(z,member,cols):
    with z.open(member) as stream:
        df=pd.read_csv(stream,usecols=lambda k:k.strip() in cols,encoding_errors="replace",low_memory=False)
    df.columns=df.columns.str.strip()
    check(df.columns.is_unique and set(df.columns)==set(cols),"Ambiguous projected fields")
    return df[cols]
def reservoir(lengths,seed):
    rng=np.random.default_rng(seed); ids=np.empty(0,np.int64); keys=np.empty(0); offset=0
    for size in lengths:
        for lo in range(0,size,250000):
            count=min(250000,size-lo)
            ids=np.r_[ids,np.arange(offset,offset+count)]
            keys=np.r_[keys,rng.random(count)]
            offset+=count
            if len(ids)>200000:
                keep=np.argpartition(keys,199999)[:200000];ids=ids[keep];keys=keys[keep]
    return ids
def audit():
    ds=ROOT/"Data_sets"
    a=ds/"CIC-IDS2017.zip";b=ds/"GeneratedLabelledFlows.zip"
    manifest=MAN/"cic_alignment.json"
    sig=token(signature("alignment"),sha(a),sha(b),sha(ds/"GeneratedLabelledFlows.md5"))
    if intact(manifest,sig):return
    with b.open("rb") as f:md5_ok=hashlib.file_digest(f,"md5").hexdigest()==load(ds/"GeneratedLabelledFlows.md5").split()[0]
    checks=[];matrices=[];lengths=[];protocols=[]
    with ZipFile(a) as left, ZipFile(b) as right:
        ma,mb=members(left),members(right)
        check(set(ma)==set(mb),"Member names differ")
        for name,member in ma.items():
            ha,hb=header(left,member),header(right,mb[name])
            cols=[k for k in ha if k not in ("Label","Destination Port") and ha.count(k)==hb.count(k)==1]
            required=["Flow Duration","Total Fwd Packets","Total Backward Packets"]
            check(set(required)<=set(cols),"Primitive columns")
            # Stream all rows in bounded batches. Identical shared records with
            # conflicting protocol values cannot be disambiguated by their order.
            duplicate_codes=[];row_count=0;unmatched=0;different=0;ambiguous=0
            def stream(z,m,fields):
                with z.open(m) as f:
                    yield from pd.read_csv(f,usecols=lambda k:k.strip() in fields,chunksize=35000,
                                          low_memory=False,encoding_errors="replace")
            from itertools import zip_longest
            for l,r in zip_longest(stream(left,member,cols),stream(right,mb[name],cols+["Protocol"])):
                if l is None or r is None:
                    unmatched+=len(l if r is None else r);continue
                l.columns=l.columns.str.strip();r.columns=r.columns.str.strip()
                check(l.columns.is_unique and r.columns.is_unique,"Duplicate selected names")
                unmatched+=abs(len(l)-len(r))
                n=min(len(l),len(r))
                lx=l[cols].iloc[:n].astype("float64");rx=r[cols].iloc[:n].astype("float64")
                x=lx.to_numpy();y=rx.to_numpy()
                different+=int((~((x==y)|(np.isnan(x)&np.isnan(y)))).any(axis=1).sum())
                h=pd.util.hash_pandas_object(lx,index=False).to_numpy()
                code=pd.to_numeric(r["Protocol"].iloc[:n],errors="coerce").fillna(-1).astype(int).to_numpy()
                duplicate_codes.append(pd.DataFrame(dict(h=h,code=code)))
                features=lx[required].to_numpy(copy=True)
                features[:,0]*=1e-6
                matrices.append(features.astype("float32")); protocols.append(code)
                row_count+=n
            dup=pd.concat(duplicate_codes,ignore_index=True)
            ambiguous=int((dup.groupby("h").code.nunique()>1).sum())
            checks.append(dict(member=name,rows=row_count,numeric_fields=len(cols),different_rows=different,
                missing_rows=unmatched,ambiguous_groups=ambiguous,protocol_present="Protocol" in hb,
                excluded_duplicate_headers="|".join(k for k,n in Counter(ha).items() if n>1),
                original_crc=hex(left.getinfo(member).CRC),alternate_crc=hex(right.getinfo(mb[name]).CRC)))
            lengths.append(row_count)
            print(name,row_count,different,ambiguous,flush=True)
    inv=inventory()
    mat=np.vstack(matrices)
    selected=[]
    for e,seed in (("E1",11),("E2",42)):
        sd=inv[inv.experiment==e].iloc[0].source_digest
        ids=reservoir(lengths,seed)
        delta=(matrix(sd)[:,:3]!=mat[ids]).any(axis=1)
        selected.append(dict(cohort=sd,sampling_seed=seed,position_hash=digest(ids),mismatches=int(delta.sum())))
    df=table("row_alignment",checks);table("sample_alignment",selected)
    ok=md5_ok and not df[["different_rows","missing_rows","ambiguous_groups"]].to_numpy().any() and not any(r["mismatches"] for r in selected)
    exclusions=[dict(field="protocol",status="excluded",reason=("CIC row identity unresolved" if not ok else "CIC row positions verified. Cross-export protocol semantics and unknown-category treatment remain unverified for the shared cohort.")),
                dict(field="directional_bytes",status="excluded",reason="Payload and IP byte counters lack verified layer equivalence across exporters")]
    table("feature_exclusions",exclusions)
    save(MAN/"archive_alignment.json",dict(md5_ok=md5_ok,original_sha256=sha(a),alternate_sha256=sha(b),
          position_checks_passed=bool(ok),scope="CIC alternate export only",codes=np.unique(np.concatenate(protocols)).tolist()))
    from .base import T
    stamp(manifest,sig,[T/"row_alignment.csv",T/"sample_alignment.csv",T/"feature_exclusions.csv",MAN/"archive_alignment.json"])
