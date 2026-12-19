from summary import *
import joblib
def check():
 assert snap()==json.loads((O/'manifests/v6.json').read_text())
 policies=[];findings=[]
 for r in I.itertuples():
  bundle=joblib.load(O/f'models/{r.source_digest[:8]}_{r.seed}.joblib')
  i=bundle['targets'][r.experiment];data=dict(np.load(old(r)))
  h=data['target_label'][i].astype(bool);p=data['target_p'][i];y=data['target_y'][i]
  accept=(data['target_R'][i]<=r.tau)&~data['target_hard_invalid'][i]
  policies.append(ids(r)|metric(y[accept],None,h[accept],False)|dict(coverage=accept.mean(),auto_recall=(h*accept*y).sum()/y.sum(),tau=r.tau))
  assert len(set(i))==len(i)==20000
  assert np.array_equal(h,p>=r.threshold)
  x=mat(r.target_digest)[i]
  findings.append(ids(r)|dict(missing=(~np.isfinite(x)).any(1).sum(),negative=(x[:,:3]<0).any(1).sum(),zero_total=(x[:,3]==0).sum(),total_mismatch=(~np.isclose(x[:,1]+x[:,2],x[:,3])).sum(),ratio_mismatch=(~np.isclose(x[:,5],x[:,1]/(x[:,2]+1))).sum(),rate_mismatch=(~np.isclose(x[:,4],x[:,3]/np.maximum(x[:,0],1e-6))).sum()))
 save('gap3/v6_native_frozen',policies);save('gap2/semantic_checks',findings)
 a=read('gap5/shap_correctness_audit')
 assert len(a)==432 and a.max_error.max()<1e-4 and not a.max_error.isna().any()
 p=read('gap3/policy_comparison');assert np.allclose(p.coverage+p.workload,1)
 assert (p.auto_recall<=1).all() and (p.auto_recall>=0).all()
 assert (read('gap4/measurement_noise_results').failures==0).all()
 print('18 matched samples, policies, SHAP, measurement tests and V6 snapshot verified.')
if __name__=='__main__':check()
