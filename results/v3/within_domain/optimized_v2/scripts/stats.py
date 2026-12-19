"""Paired group bootstrap and validation checks for the final, full-coverage cohort."""
from data import *
from scipy.stats import wilcoxon
def collect(tag):
    files=list(T.glob(f'*_*_{tag}.csv'))
    assert len(files)==9,(tag,len(files))
    return pd.concat([pd.read_csv(path) for path in sorted(files)],ignore_index=True)
def adjust(p):
    o=np.argsort(p)
    a=np.zeros(len(p))
    a[o]=np.minimum(1,np.maximum.accumulate(np.array(p)[o]*np.arange(len(o),0,-1)))
    return a
def stats():
    results=collect('final')
    assert len(results)==72 and not results.duplicated(['dataset','seed','condition']).any()
    results['p_holm']=adjust(results.mcnemar_p)
    results['passed']=results.accuracy>=.90
    results['balanced_pass']=results.balanced>=.90
    results['fpr_pass']=results.fpr<=.05
    boot=[]
    for (ds,seed),df in results.groupby(['dataset','seed']):
        data=np.load(O/f'manifests/{ds}_{seed}_final.npz')
        pred=data['p']>=data['threshold']
        good=pred==data['y']
        assert np.allclose(good.mean(axis=1),df.accuracy)
        _,inv=np.unique(data['group'],return_inverse=True)
        sizes=np.bincount(inv)
        diff=np.column_stack([np.bincount(inv,weights=row) for row in data['difference']])
        rng=np.random.default_rng(seed)
        samples=[]
        for _ in range(20):
            weights=rng.poisson(1,size=(50,len(sizes))).astype(float)
            samples.extend((weights@diff)/(weights@sizes)[:,None])
        for i,(lo,hi) in enumerate(np.quantile(samples,[.025,.975],axis=0).T):
            boot.append(dict(dataset=ds,seed=seed,condition=f'R{i}',gain_lo=lo,gain_hi=hi))
    results=results.merge(pd.DataFrame(boot),on=['dataset','seed','condition'])
    results.to_csv(T/'outcomes.csv',index=False)
    mat=results.pivot_table(index='condition',columns='dataset',values='accuracy')
    mat['overall']=mat.mean(axis=1)
    mat.to_csv(T/'target_matrix.csv')
    print(mat)
    summary=results.groupby('dataset')[['old_accuracy','accuracy','balanced','recall','macro_f1','fpr','gain']].mean()
    print(summary)
    print('Wilcoxon',wilcoxon(summary.gain,alternative='greater'))
    summary.to_csv(T/'summary.csv')
    for tag in ['screen','trials','thresholds','cost','xai','risk','importance']:
        items=[]
        for f in sorted(T.glob(f'*_*_{tag}.csv')):
            ds,seed,_=f.stem.split('_')
            items.append(pd.read_csv(f).assign(dataset=ds,seed=int(seed)))
        assert len(items)==9,tag
        pd.concat(items).to_csv(T/f'{tag}.csv',index=False)
if __name__=='__main__':stats()
