from common import *
def run(s):
 rows=[]
 for r in I[I.seed==s].itertuples():
  m,z,idx,b,raw,X,T,Y=inputs(r);rng=np.random.default_rng(s)
  for k in range(12):
   x=raw[:,:3].copy();n=len(x);dup=0;inconsistent=np.zeros(n,bool);flag=np.zeros(n,bool)
   if k in [1,2,3,11]:
    a={1:.01,2:.05,3:.10,11:.05}[k];x[:,0]*=rng.uniform(1-a,1+a,n)
   if k in (4,11):x[rng.random(n)<.05,0]=np.nan
   if k==5:x[:n//10,2]=np.nan
   if k==6:x[:,0]=x[:,0].round(2)
   if k in (7,11):x[:,0]=x[:,0].round(3)
   if k==8:x[:,0]=np.floor(x[:,0]*1000)/1000
   if k==9:
    # Inject repeated event IDs and keep first occurrence, preserving distinct equal-valued flows.
    events=np.r_[np.arange(n),np.arange(n//10)]
    dup=len(events)-len(np.unique(events));x=x[events][np.unique(events,return_index=True)[1]]
   if k in (10,11):
    totals=raw[:,3].copy();totals[:n//20]+=1;inconsistent=~np.isclose(totals,x[:,1]+x[:,2])
   flag=(~np.isfinite(x).all(1))|(x<0).any(1)|(x[:,1]+x[:,2]<=0)|inconsistent
   v=transform(x,m['med'][:3]);p=cal(b,v);h=p>=b['h'];d=metric(Y,p,h,False)
   if not k:clean=d;hc=h
   rows.append(ids(r)|d|dict(condition=k,flags=flag.mean(),duplicates_removed=dup,failures=(~np.isfinite(p)).sum(),balanced_loss=clean['balanced']-d['balanced'],recall_loss=clean['recall']-d['recall'],consistency=(h==hc).mean(),benign_consistency=(h==hc)[Y==0].mean(),attack_consistency=(h==hc)[Y==1].mean()))
 dump(s,dict(quality=rows))
if __name__=='__main__':run(int(sys.argv[1]))
