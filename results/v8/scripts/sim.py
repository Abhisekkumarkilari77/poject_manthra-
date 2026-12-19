import numpy as np
from scipy.stats import rankdata
def cos(a,b):
 den=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
 return np.divide((a*b).sum(1),den,out=np.full(len(a),np.nan),where=den>0)
def quality(a,b):
 x,y=abs(a),abs(b);i,j=np.triu_indices(x.shape[1],1)
 u,v=[np.sign(z[:,i]-z[:,j]) for z in (x,y)]
 r,t=[rankdata(z,axis=1) for z in (x,y)]
 h,k=[np.argsort(-z,axis=1)[:,:3] for z in (x,y)]
 return dict(cosine=np.nanmean(cos(a,b)),top1=np.mean(h[:,0]==k[:,0]),top3=np.mean((h[:,:,None]==k[:,None,:]).any(2)),spearman=np.nanmean(cos(r-r.mean(1)[:,None],t-t.mean(1)[:,None])),kendall=np.nanmean(cos(u,v)))

