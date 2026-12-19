from evaluate import *
from scipy.stats import spearmanr
def explain(ds,seed):
    key=f'{ds}_{seed}'
    if (T/f'{key}_xai.csv').exists():return
    if not (T/f'{key}_final.csv').exists():return
    x,y,tr,c,v,t,names,med=dataset(ds,seed)
    obj=joblib.load(O/f'models/{key}_final.joblib')
    m=obj['model']
    rng=np.random.default_rng(seed*100+6)
    ix=np.sort(rng.choice(len(t),200,replace=False))
    z=x[t[ix]]
    def contributions(a):
        return m.booster_.predict(a,pred_contrib=True,num_threads=2)
    def forward(a):
        p=apply(obj['calibrator'],m.predict_proba(a)[:,1])
        q=np.clip(p,1e-10,1-1e-10)
        d=np.log1p(abs(obj['scaler'].transform(a))).mean(axis=1)/obj['distance_scale']
        sig=np.c_[-q*np.log2(q)-(1-q)*np.log2(1-q),np.minimum(d,1),(a[:,:3]<0).mean(axis=1)]
        r=obj['risk_model'].predict_proba(sig)[:,1] if obj['risk_model'] else sig@obj['weights']
        return p,r
    p,r=forward(z)
    np.testing.assert_allclose(p,np.load(O/f'manifests/{key}_final.npz')['p'][0,ix])
    inspect=r>obj['inspect']
    masks=dict(always=np.ones(200,bool),event=inspect,frozen=(r>obj['explain'])|inspect,adaptive=r>np.quantile(r,.8))
    ref=contributions(z)
    np.testing.assert_allclose(ref.sum(axis=1),m.booster_.predict(z,raw_score=True),atol=1e-6)
    ref=ref[:,:-1]
    bg=x[tr].mean(axis=0)
    def fidelity(a,phi):
        if not len(a):return np.nan
        return deletion_fidelity(m,a,phi,bg,k=3,seed=seed)['fidelity_gap']
    meta=dict(dataset=ds,seed=seed)
    costs=[]
    for rep in range(3):
        for name in rng.permutation(list(masks)):
            mask=masks[name]
            start=perf_counter()
            forward(z)
            t0=perf_counter()
            phi=contributions(z[mask])[:,:-1] if mask.any() else ref[:0]
            end=perf_counter()
            costs.append(dict(**meta,repeat=rep,strategy=name,explained=mask.mean(),capture=mask[inspect].mean() if inspect.any() else np.nan,
                         latency_ms=1000*(end-start)/len(z),shap_ms=1000*(end-t0),fidelity=fidelity(z[mask&inspect],phi[inspect[mask]])))
    pd.DataFrame(costs).to_csv(T/f'{key}_cost.csv',index=False)
    pd.DataFrame({'feature':names,'mean_abs_shap':np.abs(ref).mean(axis=0),'gain':m.booster_.feature_importance('gain')}).sort_values('mean_abs_shap',ascending=False).to_csv(T/f'{key}_importance.csv',index=False)
    rows=[]
    for i,a in enumerate(conditions(z,seed+505,med)):
        phi=contributions(a)[:,:-1]
        rows.append(dict(**meta,condition=f'R{i}',**stability(ref,phi,3),overlap5=overlap_at_k(ref,phi,5).mean(),
             consistency=consistency(obj['scaler'].transform(a),phi),fidelity=fidelity(a,phi)))
    pd.DataFrame(rows).to_csv(T/f'{key}_xai.csv',index=False)
    print(key,flush=True)
if __name__=='__main__':
    for ds in ['unsw','ton','cic']:
        for seed in (11,22,42):explain(ds,seed)
