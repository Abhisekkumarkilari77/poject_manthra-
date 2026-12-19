from data import *
import warnings
warnings.filterwarnings('ignore',message='X does not have valid feature names')
from lightgbm import LGBMClassifier
import optuna
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
optuna.logging.set_verbosity(optuna.logging.WARNING)

def conditions(x,seed,median):
    rng=np.random.default_rng(seed)
    u=rng.uniform(-1,1,len(x))
    miss=rng.choice(len(x),round(.05*len(x)),replace=False)
    for i,noise in enumerate([0,.01,.05,.10,0,0,0,.05]):
        z=x.copy()
        if noise: z[:,0]*=1+noise*u
        if i in (5,7): z[:,4]=z[:,4].round(2)
        if i in (6,7): z[:,0]=z[:,0].round(3)
        if i in (4,7): z[miss,0]=median
        yield z
def metrics(y,p,threshold):
    scores=[]
    for label in [0,1]:
        v=np.sort(p[y==label])
        scores.append(1-np.searchsorted(v,threshold)/len(v))
    fpr,rec=scores
    a=y.mean()
    tp,fp,tn,fn=a*rec,(1-a)*fpr,(1-a)*(1-fpr),a*(1-rec)
    return dict(accuracy=tp+tn,balanced=(1+rec-fpr)/2,macro_f1=tp/(2*tp+fp+fn)+tn/(2*tn+fp+fn),recall=rec,fpr=fpr,precision=tp/np.maximum(tp+fp,1e-12))
def grid(y,p):
    th=np.arange(5,100)/100
    frames=[pd.DataFrame(metrics(y,q,th)) for q in p]
    g=sum(frames)/len(frames)
    g['worst']=np.min([f.accuracy for f in frames],axis=0)
    g['threshold']=th
    g['objective']=.4*frames[0].accuracy+.3*g.accuracy+.3*g.worst
    quality=.35*g.accuracy+.25*g.macro_f1+.25*g.recall+.15*g.balanced
    g['score']=.65*g.objective+.35*quality-.25*(g.fpr-.05).clip(lower=0)-.25*(.9-g.recall).clip(lower=0)
    return g
def apply(cal,p):
    if cal is None:return p
    if hasattr(cal,'predict_proba'):return cal.predict_proba(p.reshape(-1,1))[:,1].reshape(p.shape)
    return cal.predict(p.ravel()).reshape(p.shape)
def model(seed,params):
    return LGBMClassifier(random_state=seed,n_jobs=3,verbosity=-1,force_col_wise=True,**params)
def train(ds,seed):
    key=f'{ds}_{seed}'
    if (T/f'{key}_scores.csv').exists():return
    x,y,tr,c,v,t,names,med=dataset(ds,seed)
    print('Training',key,len(tr),flush=True)
    rng=np.random.default_rng(seed)
    sub=rng.choice(tr,14000,replace=False)
    val=rng.choice(v,2000,replace=False)
    Vx=np.vstack(list(conditions(x[val],seed+100,med)))
    def objective(trial):
        params=dict(n_estimators=trial.suggest_int('n_estimators',100,220,step=40),
            num_leaves=trial.suggest_int('num_leaves',12,52,step=8),
            learning_rate=trial.suggest_float('learning_rate',.035,.18,log=True),
            min_child_samples=trial.suggest_int('min_child_samples',10,80),
            colsample_bytree=trial.suggest_float('colsample_bytree',.6,1),
            reg_lambda=trial.suggest_float('reg_lambda',.1,10,log=True),
            class_weight=trial.suggest_categorical('class_weight',[None,'balanced']))
        m=model(seed,params).fit(x[sub],y[sub])
        return grid(y[val],m.predict_proba(Vx)[:,1].reshape(8,-1)).score.max()
    store=O/f'optimization/{key}.log'
    storage=optuna.storages.JournalStorage(optuna.storages.journal.JournalFileBackend(str(store),lock_obj=optuna.storages.journal.JournalFileOpenLock(str(store))))
    study=optuna.create_study(study_name=key,storage=storage,load_if_exists=True,direction='maximize',sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective,n_trials=max(0,30-len(study.get_trials(states=[optuna.trial.TrialState.COMPLETE]))))
    study.trials_dataframe().to_csv(T/f'{key}_trials.csv',index=False)
    print('Tuned',key,study.best_value,flush=True)
    aug=rng.choice(tr,len(tr)//4,replace=False)
    extra=next(z for i,z in enumerate(conditions(x[aug],seed+200,med)) if i==7)
    m=model(seed,study.best_params).fit(np.vstack([x[tr],extra]),np.r_[y[tr],y[aug]])
    pc=m.predict_proba(x[c])[:,1]
    pv=np.array([m.predict_proba(z)[:,1] for z in conditions(x[v],seed+300,med)])
    choices={'raw':None,'sigmoid':LogisticRegression().fit(pc[:,None],y[c]),'isotonic':IsotonicRegression(out_of_bounds='clip').fit(pc,y[c])}
    grids=[]
    for label,cal in choices.items():
        q=apply(cal,pv)
        g=grid(y[v],q)
        g['calibration']=label
        g['brier']=np.mean((q-y[v])**2)
        grids.append(g)
    g=pd.concat(grids,ignore_index=True)
    g.to_csv(T/f'{key}_thresholds.csv',index=False)
    best=g.loc[(g.score-.1*g.brier).idxmax()]
    cal=choices[best.calibration]
    threshold=best.threshold
    joblib.dump((m,cal,threshold,names),O/f'models/{key}.joblib')
    rows=[]
    probs=[]
    for i,z in enumerate(conditions(x[t],seed+404,med)):
        p=apply(cal,m.predict_proba(z)[:,1])
        probs.append(p)
        rows.append(dict(dataset=ds,seed=seed,condition=f'R{i}',n=len(t),threshold=threshold,calibration=best.calibration,
            **metrics(y[t],p,threshold),roc_auc=roc_auc_score(y[t],p),pr_auc=average_precision_score(y[t],p),brier=np.mean((p-y[t])**2)))
    np.savez_compressed(O/f'manifests/{key}_pred.npz',p=probs,y=y[t],threshold=threshold)
    pd.DataFrame(rows).to_csv(T/f'{key}_scores.csv',index=False)
    print(key,'clean',rows[0]['accuracy'],'worst',min(r['accuracy'] for r in rows),flush=True)
if __name__=='__main__':
    for ds in sys.argv[1:] or ['unsw','ton','cic']:
        for seed in [11,22,42]:train(ds,seed)


