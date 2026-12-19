"""Enforce the validation safeguards and evaluate frozen models on full holdouts."""
from train import *
from time import perf_counter,sleep
from scipy.stats import binomtest
from src.explainability.reliability import stability,overlap_at_k,consistency,deletion_fidelity
sys.path.insert(0,str(O.parent))
from run_within_preflight_and_g1_to_g3 import load_system_and_splits,DATASETS,score_signals_numpy
from sklearn.preprocessing import RobustScaler

def evaluate(ds,seed):
    key=f'{ds}_{seed}'
    if (T/f'{key}_final.csv').exists():return
    while not (T/f'{key}_scores.csv').exists():sleep(5)
    x,y,tr,c,v,t,names,med=dataset(ds,seed)
    model0,_,_,cols=joblib.load(O/f'models/{key}.joblib')
    assert cols==names
    grids=pd.read_csv(T/f'{key}_thresholds.csv')
    feasible=grids[(grids.fpr<=.05)&(grids.recall>=.9)]
    pool=feasible if len(feasible) else grids
    best=pool.loc[(pool.score-.1*pool.brier).idxmax()]
    th=best.threshold
    pc=model0.predict_proba(x[c])[:,1]
    cal={'raw':None,'sigmoid':LogisticRegression().fit(pc[:,None],y[c]),'isotonic':IsotonicRegression(out_of_bounds='clip').fit(pc,y[c])}[best.calibration]
    def prob(z):return apply(cal,model0.predict_proba(z)[:,1])
    scaler=RobustScaler().fit(x[tr])
    def dist(z):return np.log1p(abs(scaler.transform(z))).mean(axis=1)
    scale=max(np.quantile(dist(x[tr]),.99),1e-6)
    def signal(z,p):
        q=np.clip(p,1e-10,1-1e-10)
        return np.c_[-q*np.log2(q)-(1-q)*np.log2(1-q),np.minimum(1,dist(z)/scale),(z[:,:3]<0).mean(axis=1)]
    pv=prob(x[v])
    sig=signal(x[v],pv)
    err=(pv>=th)!=y[v]
    lr=LogisticRegression(class_weight='balanced',max_iter=500).fit(sig,err) if len(np.unique(err))>1 else None
    def aurc(r,e):
        a=e[np.argsort(r,kind='stable')]
        return np.mean(np.cumsum(a)/np.arange(1,len(a)+1))
    ds0='WITHIN_'+ds.upper()
    a=json.loads((O.parent/'manifests/preflight_within.json').read_text())['models'][f'{ds0}_s{seed}']
    orig,_,_,_,raw,target=load_system_and_splits(R/a['model_path'],*DATASETS[ds0][:2],seed)
    assert np.array_equal(y[t],target)
    weights=min(([i/10,j/10,(10-i-j)/10] for i in range(11) for j in range(11-i)),key=lambda w:aurc(sig@w,err))
    def risk(s):return lr.predict_proba(s)[:,1] if lr else s@weights
    tau=np.quantile(risk(sig),.80)
    inspect_tau=np.quantile(risk(sig),.90)
    joblib.dump(dict(model=model0,calibrator=cal,threshold=th,columns=names,scaler=scaler,distance_scale=scale,
        weights=weights,risk_model=lr,explain=tau,inspect=inspect_tau),O/f'models/{key}_final.joblib')
    prev=pd.read_csv(O.parent/'tables/within_gap4_condition_results.csv')
    prev=prev[(prev.dataset==ds0)&(prev.seed==seed)].sort_values('condition')
    rows=[]; curves=[]; probs=[]; paired=[]
    yy=y[t]
    for i,(z,old) in enumerate(zip(conditions(x[t],seed+404,med),conditions(raw.to_numpy(dtype=float),seed+404,np.nan))):
        p=prob(z)
        probs.append(p)
        e=(p>=th)!=yy
        # Reproduce the frozen six-feature decision path without querying the unused domain model.
        pipe=getattr(orig.pre,'inner',orig.pre).named_transformers_['num']
        imp=pipe.named_steps['imp'].statistics_
        sc=pipe.named_steps['sc']
        transformed=((np.where(np.isnan(old),imp,old)-sc.center_)/sc.scale_).astype('float32')
        original_p=orig.clf.predict_proba(transformed)[:,1]
        if orig.cal is not None: original_p=orig.cal.predict(original_p)
        old_pred=original_p>=orig.cfg.threshold
        old_e=old_pred!=yy
        assert abs((1-old_e.mean())-prev.iloc[i].accuracy)<1e-9
        paired.append(old_e.astype('int8')-e.astype('int8'))
        win=int((old_e&~e).sum()); loss=int((~old_e&e).sum())
        meta=dict(dataset=ds,seed=seed,condition=f'R{i}')
        rows.append(dict(**meta,n=len(t),threshold=th,calibration=best.calibration,feasible=bool(len(feasible)),**metrics(yy,p,th),
            old_accuracy=1-old_e.mean(),gain=old_e.mean()-e.mean(),wins=win,losses=loss,mcnemar_p=binomtest(win,win+loss).pvalue if win+loss else 1,
            roc_auc=roc_auc_score(yy,p),pr_auc=average_precision_score(yy,p),brier=np.mean((p-yy)**2)))
        s=signal(z,p)
        u,d,h=s.T
        for name,r in dict(U=u,D=d,V=h,UD=u+d,UV=u+h,DV=d+h,Original=s@orig.cfg.weights,Optimized=s@weights,Logistic=risk(s)).items():
            order=np.argsort(r,kind='stable')
            area=aurc(r,e)
            for cov in [.7,.8,.9,.95,1.]:
                ix=order[:round(len(t)*cov)]
                sub=yy[ix]
                curves.append(dict(**meta,policy=name,coverage=cov,aurc=area,accuracy=1-e[ix].mean(),risk=e[ix].mean(),
                    recall=1-e[ix][sub==1].mean(),fpr=e[ix][sub==0].mean()))
    np.savez_compressed(O/f'manifests/{key}_final.npz',y=yy,p=probs,threshold=th,difference=paired,group=pd.util.hash_pandas_object(raw,index=False).values)
    pd.DataFrame(curves).to_csv(T/f'{key}_risk.csv',index=False)
    print(key,rows[0]['accuracy'],rows[0]['fpr'],flush=True)
    pd.DataFrame(rows).to_csv(T/f'{key}_final.csv',index=False)
if __name__=='__main__':
    for ds in ['unsw','ton','cic']:
        for seed in [11,22,42]: evaluate(ds,seed)
