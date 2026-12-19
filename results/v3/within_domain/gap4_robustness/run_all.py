"""Full holdout evaluation. Run from any directory with the project environment."""
import os, sys, hashlib, json
from pathlib import Path
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[k]='1'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run_within_preflight_and_g1_to_g3 import (ROOT,OUT,FEATURE_COLS,DATASETS,load_system_and_splits,
    score_signals_numpy,compute_aurc,LogisticRegression,np,pd)
from sklearn.metrics import f1_score,roc_auc_score,average_precision_score
T=OUT/'tables'
M=OUT/'manifests'
models=json.loads((M/'preflight_within.json').read_text())['models']
def hashes():
    return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for a in models.values() for p in (ROOT/a['model_path']).parent.glob('*') if p.is_file()}

def conditions(x,seed):
    rng=np.random.default_rng(seed+404)
    offset=rng.uniform(-1,1,len(x))
    missing=rng.choice(len(x),round(.05*len(x)),replace=False)
    for i in range(8):
        z=x.astype('float64').copy()
        if i in [1,2,3,7]:
            z.flow_duration_s*=1+offset*{1:.01,2:.05,3:.1,7:.05}[i]
        if i in [5,7]: z.packet_rate=z.packet_rate.round(2)
        if i in [6,7]: z.flow_duration_s=z.flow_duration_s.round(3)
        if i in [4,7]: z.loc[missing,'flow_duration_s']=np.nan
        yield 'R'+str(i),z

def mean(x):
    return x.mean() if len(x) else np.nan

def run():
    before=hashes()
    leakage=pd.read_csv(M/'leakage_within.csv')
    assert len(models)==len(leakage)==9 and leakage.leakage_passed.all()
    records,methods,inventory,quality=[],[],[],[]
    for ident,a in models.items():
        print(ident,flush=True)
        ds=ident.rsplit('_s',1)[0]
        seed=a['seed']
        assert before[a['model_path']]==a['model_sha256']
        obj,tr,cal,val,x,y=load_system_and_splits(ROOT/a['model_path'],*DATASETS[ds][:2],seed)
        assert len(x)==a['test_rows'] and y.sum()==a['test_attacks'] and len(obj.clf.estimators_)==200
        assert obj.cfg.threshold==a['threshold'] and obj.cfg.tau==a['tau']
        sizes=[len(s.raw) for s in (tr,cal,val)]+[len(x)]
        check=leakage.query('dataset==@ds and seed==@seed').iloc[0]
        assert sizes==check[['train_rows','cal_rows','val_rows','test_rows']].tolist()
        inventory.append(dict(**check.to_dict(),attacks=y.sum(),benign=len(y)-y.sum(),threshold=obj.cfg.threshold,tau=obj.cfg.tau,trees=200,hash_verified=True))
        pred,_,u,d,v,_=score_signals_numpy(obj,val.raw)
        errors=(pred!=np.asarray(val.y)).astype(int)
        lr=LogisticRegression(class_weight='balanced',max_iter=500,random_state=seed).fit(np.c_[u,d,v],errors) if len(np.unique(errors))>1 else None
        for cond,z in conditions(x,seed):
            key=dict(dataset=ds,seed=seed,condition=cond)
            pred,p,u,d,v,r=score_signals_numpy(obj,z)
            assert np.isfinite([p,u,d,v,r]).all()
            quality.append(dict(**key,missing=int(z.isna().sum().sum()),changed_rows=int((~(z.eq(x)|(z.isna()&x.isna()))).any(axis=1).sum()),finite_scores=True,logistic_fallback=lr is None))
            gate=(r<=obj.cfg.tau)&(v==0)
            if cond=='R0': ref,accept=pred,gate
            err=pred!=y
            recall=pred[y==1].mean()
            records.append(dict(**key,accuracy=1-err.mean(),precision=mean(y[pred==1]),attack_recall=recall,
                macro_f1=f1_score(y,pred,average='macro'),fpr=pred[y==0].mean(),fnr=1-recall,roc_auc=roc_auc_score(y,p),
                average_precision=average_precision_score(y,p),coverage=gate.mean(),selective_risk=mean(err[gate]),
                inspection_rate=1-gate.mean(),prediction_change=(pred!=ref).mean(),gate_change=(gate!=accept).mean()))
            scores=dict(RF=None,Confidence=np.minimum(p,1-p),Uncertainty=u,Distance=d,QACS=r,
                        Logistic=lr.predict_proba(np.c_[u,d,v])[:,1] if lr else r)
            for method,score in scores.items():
                if score is not None:
                    order=np.argsort(score,kind='stable')
                    area=compute_aurc(score,~err)
                for cov in ([1.] if score is None else [.7,.8,.9]):
                    idx=np.arange(len(y)) if score is None else order[:round(cov*len(y))]
                    yy,pp=y[idx],pred[idx]
                    methods.append(dict(**key,method=method,target=cov,coverage=len(idx)/len(y),inspection_rate=1-len(idx)/len(y),
                        accepted_accuracy=1-err[idx].mean(),selective_risk=err[idx].mean(),accepted_recall=mean(pp[yy==1]),
                        accepted_fpr=mean(pp[yy==0]),aurc=area if score is not None else np.nan))
    assert before==hashes()
    (M/'within_gap4_preflight.json').write_text(json.dumps(dict(unchanged=True,files=before),indent=2))
    for tag,rows in [('dataset_inventory',inventory),('leakage_checks',leakage),('condition_results',records),
                     ('defense_comparison',methods),('data_quality_checks',quality)]:
        pd.DataFrame(rows).to_csv(T/f'within_gap4_{tag}.csv',index=False)
if __name__=='__main__':
    run()
    from split_audit import audit
    audit()
    from replay import replay
    replay()
    from report import build
    build()


