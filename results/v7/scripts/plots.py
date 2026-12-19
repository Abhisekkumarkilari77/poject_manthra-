from summary import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#bfccd3','text.color':'#123447','axes.titleweight':'bold'})
def plot():
 (O/'figures').mkdir(exist_ok=True)
 def finish(n,title,foot):
  fig=plt.gcf();fig.suptitle(f'{n:02}   {title}',x=.045,y=.97,ha='left',fontsize=15,fontweight='bold')
  fig.text(.045,.025,foot,fontsize=9,color='#405c72')
  fig.tight_layout(rect=[.025,.065,.97,.92]);fig.savefig(O/f'figures/{n:02}.png',dpi=155);plt.close()
 def heat(n,t,key,m,title,foot='Seed means by direction   /   values in percent',axis='experiment',factor=100):
  v=t.pivot_table(index=key,columns=axis,values=m)*factor
  fig,ax=plt.subplots(figsize=(9,max(3.5,len(v)*.38+1.7)))
  pal=LinearSegmentedColormap.from_list('ocean',['#edf5f2','#70c6bb','#084461'])
  im=ax.imshow(v,aspect='auto',cmap=pal)
  ax.set_xticks(range(len(v.columns)),v.columns);ax.set_yticks(range(len(v)),v.index)
  for (i,j),x in np.ndenumerate(v.values):
   ax.text(j,i,f'{x:.1f}' if np.isfinite(x) else 'NA',ha='center',va='center',color='white' if im.norm(x)>.64 else '#082d42')
  finish(n,title,foot)
 a=read('classification/metrics');b=read('gap2/risk_fusion_ablation');c=read('gap3/policy_comparison');d=read('gap4/measurement_noise_results');e=read('gap5/explanation_reliability')
 a['config']=a.features+' / '+a.model
 heat(1,a,'config','balanced','Balanced accuracy across classifier configurations')
 base=a[a.model=='V6'][['experiment','balanced','recall','fpr']].assign(system='V6')
 v7=d[d.condition=='R0'][['experiment','balanced','recall','fpr']].assign(system='V7')
 t=pd.concat([base,v7]).melt(['experiment','system']);t['row']=t.system+' / '+t.variable
 heat(2,t,'row','value','Matched baseline and calibrated V7 forest')
 fig,axes=plt.subplots(2,3,figsize=(9,6))
 for ax,(k,v) in zip(axes.flat,d[d.condition=='R0'].groupby('experiment')):
  m=v[['tn','fp','fn','tp']].mean().to_numpy().reshape(2,2)
  ax.imshow(m,cmap='Blues');ax.set_title(k);ax.set_xticks([0,1],['Benign','Attack']);ax.set_yticks([0,1],['Benign','Attack'])
  for (i,j),x in np.ndenumerate(m):ax.text(j,i,f'{x:,.0f}',ha='center',va='center',color='white' if x>m.max()*.55 else 'black')
 finish(3,'V7 confusion matrices','Rows show actual class, columns show predicted class. Counts are seed means.')
 def lines(n,t,k,x,y,title,xlabel,ylabel,diag=False):
  fig,ax=plt.subplots(figsize=(9,4.6))
  for name,v in t.groupby(k):
   z=v.groupby(x)[y].mean()
   ax.plot(z.index,z.values,'o-',label=name,ms=4)
  if diag:ax.plot([0,1],[0,1],'--',color='grey')
  ax.legend(loc='upper left',bbox_to_anchor=(1,1));ax.grid(alpha=.2);ax.set_ylabel(ylabel);ax.set_xlabel(xlabel)
  finish(n,title,'Cross-domain evaluation   /   averages over available runs')
 cal=read('classification/calibration');cal['center']=(cal.bin+.5)/10
 lines(4,cal,'experiment','center','observed','Calibration on target traffic','Predicted attack probability bin midpoint','Observed attack fraction',True)
 for n,m,title in [(5,'auc','Error ranking AUROC'),(6,'aurc','Area under risk–coverage curve • lower is better'),(7,'capture','Errors referred in the highest risk fifth'),(8,'collapsed','Share of runs with constant risk scores')]:heat(n,b,'method',m,title)
 lines(9,read('gap2/distributions'),'method','bin','share','Risk score distributions','Risk decile interval index (0 to 9)','Fraction of rows')
 for n,mode,col,title in [(10,'rank','risk','Accepted error at fixed coverage'),(11,'rank','auto_recall','Automatic attack recall at fixed coverage'),(12,'frozen','coverage','Source thresholds and realised coverage'),(13,'rank','fpr','False alarms among accepted benign traffic'),(14,'frozen','workload','Review workload with frozen thresholds')]:
  c['risk']=1-c.accuracy
  lines(n,c[(c['mode']==mode)&(c.policy!='P0')],'policy','requested',col,title,'Requested coverage',col.replace('_',' ').capitalize())
 for n,m,title in [(15,'balanced_drop','Balanced accuracy loss'),(16,'recall_drop','Attack recall loss'),(17,'consistency','Prediction consistency'),(18,'quality_failure','Flagged measurement share')]:heat(n,d,'condition',m,title,'Percentage points relative to clean • negative means gain' if n<17 else 'Percent of target records')
 q=e[e.method=='multi'];u=q[q.K==10]
 for n,m,title in [(19,'cosine','Attribution cosine similarity'),(20,'top3','Top-three feature overlap'),(21,'ERS','Exploratory explanation reliability')]:heat(n,u,'condition',m,title,'Ten backgrounds   /   scale multiplied by 100')
 lines(22,e[e.method!='multi'],'method','size','background','Sensitivity to source background selection','Background rows','Reference cosine')
 lines(23,q,'condition','K','cosine','Stability with repeated backgrounds','Background count','Mean cosine')
 t=read('V7_COMPLETION_MATRIX')
 fig,ax=plt.subplots(figsize=(9,4));ax.axis('off')
 for j,row in enumerate(t.itertuples()):
  for x,label in zip([0,.21,.49],[f'Gap {row.gap}',row.status,row.finding]):ax.text(x,.85-.21*j,label,fontsize=11,weight='bold' if x<.49 else 'normal')
 finish(24,'Evidence after the V7 evaluation','All four investigations ran in six directions. Status refers to the research claim.')
if __name__=='__main__':plot()
