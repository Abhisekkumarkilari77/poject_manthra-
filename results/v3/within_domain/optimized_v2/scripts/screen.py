"""Development screen. Comparisons never use holdout predictions."""
import os
os.environ['JOBLIB_MULTIPROCESSING']='0'
from train import *
from sklearn.ensemble import ExtraTreesClassifier,RandomForestClassifier,HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.base import clone
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

def screen(ds,seed):
    key=f'{ds}_{seed}'
    path=T/f'{key}_screen.csv'
    if path.exists():return
    x,y,tr,c,v,t,names,med=dataset(ds,seed)
    rng=np.random.default_rng(seed+149)
    s=rng.choice(tr,12000,replace=False)
    z=rng.choice(v,2500,replace=False)
    xx=x[s]
    yy=y[s]
    test=np.vstack(list(conditions(x[z],seed+159,med)))
    rows=[]
    def record(label,q):
        g=grid(y[z],q.reshape(8,-1))
        rows.append(dict(dataset=ds,seed=seed,model=label,**g.loc[g.score.idxmax()].to_dict()))
    base=dict(n_estimators=60,random_state=seed,n_jobs=1)
    models={'RF6':RandomForestClassifier(**base),'RF':RandomForestClassifier(**base,class_weight='balanced_subsample',min_samples_leaf=2),
        'ExtraTrees':ExtraTreesClassifier(**base),'XGBoost':XGBClassifier(**base,max_depth=6),
        'LightGBM':LGBMClassifier(**base,verbosity=-1),'CatBoost':CatBoostClassifier(iterations=60,verbose=False,random_seed=seed,thread_count=2,allow_writing_files=False),
        'HistGB':HistGradientBoostingClassifier(max_iter=60,random_state=seed)}
    preds={}
    for name,m in models.items():
        cols=6 if name=='RF6' else len(names)
        m.fit(xx[:,:cols],yy)
        preds[name]=m.predict_proba(test[:,:cols])[:,1]
        record(name,preds[name])
    members=['LightGBM','ExtraTrees','XGBoost']
    mat=np.column_stack([preds[k] for k in members])
    record('Voting',mat.mean(axis=1))
    oof=np.zeros((len(s),3))
    groups=pd.util.hash_pandas_object(pd.DataFrame(xx[:,:6]),index=False)
    for a,b in GroupKFold(3).split(xx,yy,groups):
        for j,k in enumerate(members):
            oof[b,j]=clone(models[k]).fit(xx[a],yy[a]).predict_proba(xx[b])[:,1]
    record('Stacking',LogisticRegression().fit(oof,yy).predict_proba(mat)[:,1])
    ids=[np.where(yy==k)[0] for k in (0,1)]
    cat=json.loads((O/f'configs/{key}.json').read_text())['categories']
    for label in ['under','over','cost','balanced','numeric','selected','six']:
        indices=np.arange(len(s))
        weights=None
        cols=np.arange(len(names))
        if label in ['under','over']:
            length=(min if label=='under' else max)(map(len,ids))
            indices=np.concatenate([rng.choice(g,length,replace=len(g)<length) for g in ids])
        if label=='cost':weights=np.where(yy==1,2.,1.)
        if label=='balanced':weights=1/np.bincount(yy)[yy]*len(yy)/2
        if label=='numeric':cols=[i for i,n in enumerate(names) if n not in cat]
        if label=='selected':cols=np.argsort(-models['LightGBM'].feature_importances_)[:16]
        if label=='six':cols=np.arange(6)
        m=clone(models['LightGBM']).fit(xx[indices][:,cols],yy[indices],sample_weight=weights)
        record(label,m.predict_proba(test[:,cols])[:,1])
    pd.DataFrame(rows).to_csv(path,index=False)
    print('Screened',key,flush=True)
if __name__=='__main__':
    for ds in ['unsw','ton','cic']:
        for seed in (11,22,42):screen(ds,seed)


