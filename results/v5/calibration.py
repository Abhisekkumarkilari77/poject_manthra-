"""The risk optimizer is called only through a verified source selection interface."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from src.defense.constraints import ConstraintValidator
from src.defense.risk_fusion import calibrate_weights_and_tau
from src.defense.uncertainty import uncertainty
from src.utils.leakage import DataSplit
from .base import (D,ROOT,V4,MAN,P,F6,LEVELS,KEY,sets,read,unique,table,check,signals,sid,uid,save,
                   digest,token,signature,baseline_keys,rank,accept,rates,sha,js)
from .inventory import matrix,split_file,ready

@dataclass(frozen=True)
class ValidatorOutput:
    hard_invalid:np.ndarray
    violations:np.ndarray
    positions:str
    source_digest:str

def validate(x,ids,source):
    v,h=ConstraintValidator(str(ROOT/"configs/constraints.yaml")).score(pd.DataFrame(x,columns=F6))
    return ValidatorOutput(h,v,digest(ids),source)

def fit_policy(*,split,row_ids,source_digest,validator_output,probabilities,domain,predicted_label,threshold):
    check(split.role=="source_val" and split.name==source_digest,"Selection provenance")
    check(isinstance(validator_output,ValidatorOutput) and validator_output.source_digest==source_digest,"Validator provenance")
    n=len(split.y)
    check(n and row_ids.dtype.kind in "iu" and len(np.unique(row_ids))==n and
          np.array_equal(split.X,row_ids) and digest(row_ids)==validator_output.positions,"Selection row order")
    h=validator_output.hard_invalid
    v=validator_output.violations
    for a in (probabilities,domain,v,predicted_label,split.y,row_ids,h):
        check(a.shape==(n,) and np.isfinite(a).all(),"Shape or nonfinite values")
    check(h.dtype==bool and (~h).any(),"Hard validity flags")
    for a in (probabilities,domain,v):
        check(a.dtype.kind=="f" and a.min()>=0 and a.max()<=1,"Invalid signals")
    check(split.y.dtype.kind in "iu" and np.isin(split.y,[0,1]).all() and predicted_label.dtype.kind in "iu"
          and np.array_equal(predicted_label,probabilities>=threshold),"Prediction or label mismatch")
    return calibrate_weights_and_tau(U=uncertainty(probabilities),D=domain,V=v,
        hard=h,correct=predicted_label==split.y,s_val=split,
        target_coverage=D["reporting_coverage_percent"]/100,step=.1)

def fit_selected(r,sel,p,threshold,use=None):
    with np.load(split_file(r)) as f:
        ids=f["selection"];y=f["y"][ids]
        check(np.array_equal(sel["y"],y) and np.array_equal(sel["group"],f["group"][ids]),"Source alignment")
    if use is None:use=slice(None)
    ids=ids[use];y=y[use];p=p[use]
    validation=validate(matrix(r.source_digest)[ids],ids,r.source_digest)
    check(np.array_equal(sel["hard_invalid"][use],validation.hard_invalid) and
          np.array_equal(sel["V"][use],validation.violations),"Independent validator mismatch")
    return fit_policy(split=DataSplit(r.source_digest,"source_val",ids,y),row_ids=ids,source_digest=r.source_digest,
          validator_output=validation,probabilities=p,domain=sel["D"][use],
          predicted_label=(p>=threshold).astype(int),threshold=threshold)

def combine(u,d,v,weights):
    a,b,c=weights
    return a*u+b*d+c*v

def run():
    ready()
    audit=unique(read("calibration_audit",V4/"tables"),KEY)
    ref=read("h3_policy_sensitivity",V4/"tables")
    ref=unique(ref[ref.method=="source_recalibrated"],KEY+["level"])
    baselines=[]; weights=[]; masks=[]
    tol=P["execution"]["historical_numeric_tolerance"]
    for cohort in sets():
        r=cohort[0]
        s=signals(r,"selection",True)
        fit=fit_selected(r,s,s["p"],r.threshold)
        for r in cohort:
            old=audit.loc[(r.experiment,r.seed)]
            w=fit["weights"]
            np.testing.assert_allclose([*w,fit["tau"]],[old.correct_wu,old.correct_wd,old.correct_wv,old.corrected_tau],rtol=0,atol=tol)
            t=signals(r,"target")
            ids=np.arange(r.target_rows)
            flags=validate(matrix(r.target_digest),ids,r.target_digest)
            check(np.array_equal(t["hard_invalid"],flags.hard_invalid) and np.array_equal(t["V"],flags.violations),"Target validator")
            risk=combine(t["U"],t["D"],t["V"],w)
            count=len(np.unique(risk[~flags.hard_invalid]))
            check(count==old.corrected_risk_unique,"Risk variation")
            order=rank(risk,flags.hard_invalid,baseline_keys(ids,r.target,r.seed))
            label=(t["p"]>=r.threshold).astype(int)
            key=dict(experiment=r.experiment,seed=r.seed)
            with np.load(V4/"cache"/(uid(r)+".npz")) as z:
                check(np.array_equal(label,z["target_label"]) and digest(t["p"])==digest(z["target_p"]),"Probability or label drift")
            weights.append(dict(**key,wu=w[0],wd=w[1],wv=w[2],tau=fit["tau"],unique_scores=count,
                         threshold=r.threshold,probability_hash=digest(t["p"]),class_hash=digest(label)))
            with np.load(V4/"masks"/(uid(r)+".npz")) as z:
                y=None
                for level in LEVELS:
                    mask=accept(order,len(ids),level)
                    check(np.array_equal(mask,z[f"corrected_{level}"]),f"V4 mask {uid(r)}/{level}")
                    masks.append(dict(**key,level=level,identical=True,accepted=mask.sum(),mask_hash=digest(mask)))
                    from .base import target_y
                    if y is None:y=target_y(r)
                    m=rates(y,label,mask)
                    prior=ref.loc[(r.experiment,r.seed,level)]
                    for col in prior.index.intersection(m):
                        if col=="reason":
                            check(m[col]==prior[col],"Undefined rate status")
                            continue
                        np.testing.assert_allclose(m[col],prior[col],rtol=0,atol=tol)
                    baselines.append(dict(**key,level=level,**m))
        print(sid(r),"calibration verified",flush=True)
    check(len(masks)==54,"Parity grid")
    table("baseline_replay",baselines);table("mask_parity",masks);table("calibration_audit",weights)
    save(MAN/"calibration.json",dict(signature=signature("calibration","inventory"),inputs=sha(MAN/"inputs.json"),masks=len(masks)))
def require_parity():
    m=js(MAN/"calibration.json")
    check(m==dict(signature=signature("calibration","inventory"),inputs=sha(MAN/"inputs.json"),masks=54),"Rerun V5 calibration")
