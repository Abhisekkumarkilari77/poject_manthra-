"""Check saved cross-domain results independently of notebook rendering."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
V=Path(__file__).resolve().parent
ROOT=V.parents[1]
def read(path):
    return pd.read_csv(V/path)
def same(x,y):
    np.testing.assert_allclose(x,y,rtol=1e-8,atol=1e-10,equal_nan=True)
def verify():
    keys=['experiment','seed']
    def check(d,extra,n):
        assert len(d)==n and not d.duplicated(keys+extra).any()
        assert set(map(tuple,d[keys].values))=={(f'E{i}',s) for i in range(1,7) for s in (11,22,42)}
    x=read('gap1/tables/gap1_6dir_results.csv')
    check(x,[],18)
    assert x.source.ne(x.target).all() and len(x[['source','target']].drop_duplicates())==6
    summary=read('gap1/tables/gap1_6dir_summary.csv').set_index('experiment').sort_index()
    for col in summary.columns[2:]:
        name,agg=col.rsplit('_',1)
        same(x.groupby('experiment')[name].agg(agg),summary[col])
    p=read('../v4/reassessment/tables/h1_pairs.csv')
    check(p,[],18)
    w=read('gap1/tables/gap1_within_results.csv').rename(columns={'experiment':'control_id'})
    joined=p.merge(w,on=['control_id','seed','source'],validate='many_to_one')
    assert len(joined)==18
    same(joined.within,joined.macro_f1)
    same(p.sort_values(keys).cross,x.sort_values(keys).macro_f1)
    same(p.cross-p.within,p.effect)
    d=p.groupby('experiment').effect.mean()
    same(d.mean(),read('gap1/tables/h1_6dir_statistical_results.csv').mean_diff.iloc[0])
    same(wilcoxon(d,alternative='less').pvalue,.03125)
    same(wilcoxon(d).pvalue,read('../v4/reassessment/tables/h1_tests.csv').p_raw.iloc[0])
    g=read('gap2/tables/ablation_6dir.csv')
    check(g,['ablation','mode','target_coverage'],1728)
    fixed=g[g['mode']=='matched_fixed_coverage']
    assert (fixed.coverage-fixed.target_coverage).abs().max()<.0001
    c=read('gap3_ext/tables/coverage_6dir.csv')
    check(c,['protocol','level','method'],594)
    same(c.n_total,c.n_accepted+c.n_inspect)
    same(c.coverage,c.n_accepted/c.n_total)
    same(c.selective_risk,(c.fp_accepted+c.fn_accepted)/c.n_accepted)
    for f,n in [('gap2/tables/h2_statistical_results.csv',28),('gap3_ext/tables/h3_6dir_results.csv',72),('gap4_ext/phase5/h4_6dir_statistical_results.csv',42)]:
        t=read(f)
        assert len(t)==n and t.p_holm.between(0,1).all()
        assert (t.filter(like='significant').iloc[:,0]==(t.p_holm<.05)).all()
        print(f,int((t.p_holm<.05).sum()))
    audit=json.loads((V/'gap4_ext/phase2/integrity_audit_6dir.json').read_text())
    archive=V/'gap4_ext/phase3/attack_flow_results_6dir.csv'
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==audit['archive_sha256']
    counts=pd.read_csv(archive,usecols=keys+['attack_type','budget']).groupby(keys+['attack_type','budget']).size()
    assert len(counts)==216 and counts.eq(200).all()
    sh=read('gap5_ext/phase3/shap_reliability_6dir.csv')
    check(sh,['condition'],72)
    assert sh.n_pairs.sum()==54000
    cols=['experiment','condition']
    means=read('gap5_ext/phase3/shap_reliability_summary_6dir.csv').set_index(cols).sort_index()
    same(sh.groupby(cols)[list(means)].mean(),means)
    times=read('gap6/tables/xai_latency_6dir.csv')
    check(times,['strategy'],72)
    assert times.n_flows.eq(200).all()
    h6=read('gap6/tables/h6_statistical_results.csv').set_index('strategy')
    for metric,saving in [('shap_time_s','shap'),('mean_latency_ms','latency')]:
        t=times.pivot(index=keys,columns='strategy',values=metric)
        savings=100*(1-t[h6.index].div(t.always_on,axis=0))
        for op in ['min','mean']:
            same(savings.agg(op),h6[f'{op}_{saving}_saving_pct'])
    print('Verified six directions, paired mean change',d.mean())
if __name__=='__main__':
    verify()
