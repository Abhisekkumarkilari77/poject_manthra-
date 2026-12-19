from run_all import ROOT,T,DATASETS,load_system_and_splits,pd,np,f1_score
def replay():
    gap=ROOT/'results/v3/gap1'
    original=pd.read_csv(gap/'tables/gap1_within_results.csv')
    rows=[]
    for ds,exp in zip(DATASETS,['E2','E4','E5']):
        src=DATASETS[ds][0]
        for seed in (11,22,42):
            model=gap/f'runs/{exp}_s{seed}/model/rf.joblib'
            obj,_,_,_,x,y=load_system_and_splits(model,src,src,seed)
            p=obj.cal.predict(obj.clf.predict_proba(obj.pre.transform(x))[:,1])
            pred=(p>=obj.cfg.threshold).astype(int)
            old=original.query('experiment==@ds and seed==@seed').iloc[0]
            assert len(y)==old.n_accepted+old.n_inspect and obj.cfg.threshold==old.decision_threshold
            metrics=dict(accuracy=(y==pred).mean(),macro_f1=f1_score(y,pred,average='macro'),attack_recall=pred[y==1].mean(),fpr=pred[y==0].mean())
            rows.append(dict(dataset=ds,seed=seed,model=exp,rows=len(y),threshold=obj.cfg.threshold,**metrics,
                             max_abs_error=max(abs(val-old[k]) for k,val in metrics.items())))
    result=pd.DataFrame(rows)
    print(result.to_string(index=False))
    result.to_csv(T/'within_gap4_gap1_replay.csv',index=False)
if __name__=='__main__':
    replay()
