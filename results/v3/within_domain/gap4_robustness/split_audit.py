from run_all import ROOT,T,DATASETS,models,load_system_and_splits,pd,FEATURE_COLS
from itertools import combinations

def audit():
    rows=[]
    for ident,a in models.items():
        ds=ident.rsplit('_s',1)[0]
        seed=a['seed']
        _,tr,cal,val,x,_=load_system_and_splits(ROOT/a['model_path'],*DATASETS[ds][:2],seed)
        frames=dict(train=tr.raw,cal=cal.raw,val=val.raw,test=x)
        groups={k:set(pd.util.hash_pandas_object(z[FEATURE_COLS].astype('float64'),index=False)) for k,z in frames.items()}
        counts={f'{i}_{j}':len(groups[i]&groups[j]) for i,j in combinations(groups,2)}
        rows.append(dict(dataset=ds,seed=seed,separate_test_file=ds=='WITHIN_UNSW',**counts))
    result=pd.DataFrame(rows)
    print(result.to_string(index=False))
    result.to_csv(T/'within_gap4_split_audit.csv',index=False)
if __name__=='__main__':
    audit()
