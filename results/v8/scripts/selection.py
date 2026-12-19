from common import *
from sklearn.feature_selection import mutual_info_classif
def run(s):
 out=[];weights=[]
 for r in I[I.seed==s].itertuples():
  m,z,idx,b,raw,X,T,Y=inputs(r);i=m['i'];l=m['l'];y=z['y'][i]
  a=X[i];corr=np.abs(pd.DataFrame(a).corr(method='spearman').values)
  chunks=np.array_split(np.arange(len(i)),4)
  relevance=np.array([forest(s).fit(a[j],y[j]).feature_importances_ for j in chunks])
  stable=relevance.mean(0)-relevance.std(0)
  keep=[]
  for k in (-stable).argsort():
   if stable[k]>0 and all(corr[k,j]<.85 for j in keep):keep.append(k)
  for k in range(11):weights.append(ids(r)|dict(feature=F[k],score=stable[k],kept=k in keep))
  miss=~np.isfinite(mat(r.source_digest));xt=np.c_[X,miss];tt=np.c_[T,~np.isfinite(raw)]
  candidates=[]
  for name,cols in [('FStable',keep),('F3',range(3)),('F6',range(6)),('F11',range(11)),('missing',range(22))]:
   model=forest(s).fit(xt[i][:,cols],y)
   p=prob(model,xt[l][:,cols]);h=source_threshold(z['y'][l],p);d=metric(z['y'][l],p,p>=h)
   J=.3*d['balanced']+.25*d['macro_f1']+.20*d['recall']+.15*(1-d['fpr'])+.1*(1-d['ece'])
   candidates.append((J,name,model,h,cols))
  pick=max(candidates,key=lambda row:row[0])[1]
  for J,name,model,h,cols in candidates:
   p=prob(model,tt[:,cols]);out.append(ids(r)|dict(features=name,selected=name==pick,source_objective=J)|metric(Y,p,p>=h))
 dump(s,dict(selection=out,features=weights))
if __name__=='__main__':run(int(sys.argv[1]))
