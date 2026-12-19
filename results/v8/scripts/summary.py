from common import *
import yaml
from scipy.stats import wilcoxon,rankdata
from itertools import product
folders={'classification':'grid preprocessing selection','calibration':'calibration','feature_engineering':'features','diagnostics':'shift domain errors','domain_adaptation':'adapt','domain_generalisation':'lodo','gap2':'risks','gap3':'policies constraints conformal','gap4':'quality','gap5':'stability additivity ers importance strata learneders'}
paths={k:folder+'/'+k for folder,keys in folders.items() for k in keys.split()}
def read(k):return pd.read_csv(O/(paths.get(k,k)+'.csv'))
def summarize():
 assert snap()==json.loads(Path('results/v7/manifests/v6.json').read_text())
 for name in paths:
  t=pd.concat([read('parts/'+str(s)+'_'+name) for s in [11,22,42]])
  if name!='lodo':assert len(t.groupby(['experiment','seed']))==18,name
  save(paths[name],t)
 for name,n in dict(grid=540,selection=90,calibration=90,policies=3240,quality=216,risks=504,adapt=108,lodo=18,conformal=54).items():
  assert len(read(name))==n,(name,len(read(name)))
 assert read('additivity').max_error.max()<1e-4 and read('quality').failures.sum()==0
 mapping=yaml.safe_load(Path('results/v3/gap1/feature_mapping_v3.yaml').read_text(encoding='utf8'))
 save('feature_verification/candidates',[dict(feature=k,**v) for k,v in mapping['common_features'].items()])
 for name in ['feature_contract','row_alignment','feature_exclusions','feature_quality']:save('feature_verification/'+name,pd.read_csv('results/v5/tables/'+name+'.csv'))
 save('external_validation/inventory',[dict(file=f.name,bytes=f.stat().st_size) for f in Path('Data_sets').glob('*.zip')])
 a=read('errors').query("category=='all'");v=pd.read_csv('results/v7/gap4/measurement_noise_results.csv').query('condition=="R0"')
 base=pd.concat([v.assign(version='V7'),a.assign(version='V8')])[['experiment','seed','version','balanced','recall','fpr','macro_f1']]
 save('baseline/matched',base)
 risks=read('risks');p=read('policies');d=read('quality');e=read('stability')
 curve=p[(p['mode']=='rank')].sort_values('requested').copy()
 curve['error']=1-curve.accuracy
 save('gap3/coverage_integral',[dict(experiment=k,seed=s,policy=m,partial_area=np.trapezoid(t.error,t.coverage)) for (k,s,m),t in curve.groupby(['experiment','seed','policy']) if m!='P0'])
 tests=[];detail=[]
 def compare(g,t,col,measure,left,right,sign=1):
  w=t.pivot(index='experiment',columns=['seed',col],values=measure)
  x=w.xs(left,axis=1,level=1);y=w.xs(right,axis=1,level=1);delta=(y-x)*sign
  assert delta.shape==(6,3) and delta.notna().all().all()
  u=delta.mean(axis=1).values
  rng=np.random.default_rng(42);pos=rng.integers(0,6,(10000,6,1));seeds=rng.integers(0,3,(10000,6,3))
  lo,hi=np.quantile(delta.to_numpy()[pos,seeds].mean((1,2)),[.025,.975])
  ranks=rankdata(abs(u[u!=0]));pvalue=wilcoxon(u).pvalue if len(ranks) else 1
  perm=np.mean(abs((np.array(list(product([-1,1],repeat=6)))*u).mean(1))>=abs(u.mean())-1e-14)
  tests.append(dict(gap=g,metric=measure,reference=left,candidate=right,before=x.values.mean(),after=y.values.mean(),gain=u.mean(),wins=(u>0).sum(),ci_low=lo,ci_high=hi,wilcoxon=pvalue,permutation=perm,rank_biserial=ratio(np.sign(u[u!=0])@ranks,ranks.sum())))
  for exp,row in delta.iterrows():detail.append(dict(gap=g,experiment=exp,mean=row.mean(),sd=row.std(),**{str(k):val for k,val in row.items()}))
 compare(2,risks,'method','aurc','RF0','RF8',-1)
 compare(3,p[(p['mode']=='rank')&(p.requested==.8)],'policy','auto_recall','P1','P8')
 compare(4,d,'condition','balanced',0,1)
 compare(5,e[(e.method=='exact')&(e['sample']==500)],'pair','cosine','nearest','unique')
 t=pd.DataFrame(tests).sort_values('wilcoxon');t['holm']=(t.wilcoxon*np.arange(4,0,-1)).cummax().clip(upper=1)
 save('statistics/tests',t);save('statistics/direction_effects',detail)
 effects=pd.DataFrame(detail).merge(I[['experiment','source','target']].drop_duplicates())
 save('statistics/sensitivity',[dict(gap=g,omit_role=role,omit=domain,mean=q.loc[q[role]!=domain,'mean'].mean()) for g,q in effects.groupby('gap') for role in ['source','target'] for domain in ['cic','unsw','ton']])
 save('V8_FINAL_COMPLETION_MATRIX',[dict(gap=k,status=st,finding=msg) for k,st,msg in [(2,'Unsupported','RF8 ranks errors worse than RF0'),(3,'Unsupported','Coverage and false alarm limits fail to transfer consistently'),(4,'Partial','Measurement tests complete, original robustness question open'),(5,'Partial','Reconstruction verified, similarity depends on matching')]])
 print(t.to_string(index=False))
if __name__=='__main__':summarize()

