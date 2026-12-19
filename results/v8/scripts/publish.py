from summary import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nbformat as nb
from nbconvert import HTMLExporter
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
def plots():
 (O/'figures').mkdir(exist_ok=True)
 def heat(n,title,t,key,metric,note='Mean across seeds • values multiplied by 100',factor=100):
  tab=t.pivot_table(index=key,columns='experiment',values=metric)*factor
  fig,ax=plt.subplots(figsize=(9,2+len(tab)*.35))
  im=ax.imshow(tab,cmap='GnBu',aspect='auto')
  ax.set_xticks(range(6),tab.columns);ax.set_yticks(range(len(tab)),tab.index)
  for (i,j),v in np.ndenumerate(tab.values):
   ax.text(j,i,f'{v:.1f}',ha='center',va='center',color='white' if im.norm(v)>.66 else '#112e42')
  ax.tick_params(length=0,pad=7)
  for edge in ax.spines.values():edge.set_visible(False)
  fig.suptitle(title,fontsize=15,weight='bold',x=.035,ha='left',color='#103454')
  fig.text(.035,.03,note,fontsize=9,color='#425b6c')
  fig.tight_layout(rect=[.02,.075,.98,.91]);fig.savefig(O/f'figures/{n:02}.png',dpi=150);plt.close()
 b=read('baseline/matched').melt(['version','experiment','seed']);b['row']=b.version+' / '+b.variable
 heat(1,'The cost of fewer false alarms',b,'row','value')
 heat(2,'Distribution differences by feature',read('shift'),'feature','ks','Kolmogorov–Smirnov statistic × 100, larger means greater separation')
 g=read('grid');g['row']=g.model+' / F'+g.features.astype(str)
 heat(3,'Balanced accuracy across 30 configurations',g,'row','balanced')
 heat(4,'Calibration error at transfer',read('calibration'),'method','ece')
 heat(5,'Unlabeled adaptation • balanced accuracy',read('adapt'),'method','balanced')
 r=read('risks')
 heat(6,'Can scores identify prediction errors?',r,'method','auc','Error AUROC × 100 • 50 indicates chance ranking')
 heat(7,'Risk–coverage area by fusion method',r[r.method.str.startswith('RF')],'method','aurc','Area × 100 • lower is better')
 p=read('policies');p=p[p.requested==.8]
 for n,mode,k,title in [(8,'rank','auto_recall','Automatic recall at nominal 80% coverage'),(9,'rank','fpr','False alarms among accepted benign records'),(10,'frozen','coverage','Actual coverage from source thresholds')]:heat(n,title,p[p['mode']==mode],'policy',k)
 heat(11,'Balanced accuracy loss under measurement changes',read('quality'),'condition','balanced_loss','Percentage points • negative values indicate gains')
 t=read('stability');t=t[(t['sample']==500)&(t.method=='exact')]
 heat(12,'Explanation similarity changes with pairing',t,'pair','cosine','Exact F3 cosine × 100 • restricted matching excludes distant pairs')
 heat(13,'Explaining the same source model across feature sets',read('stability').query("pair=='nearest' and sample==500"),'method','cosine','Cosine × 100 • each feature set requires a separate fit')
sections=[
('ROOT_CAUSE_ANALYSIS','Where transfer breaks down','baseline/matched',"t.groupby(['experiment','version'])[['balanced','recall','fpr']].mean()",[1,2],"""E1 and E2 train on CIC and test on UNSW and ToN. E3 and E4 train on UNSW and test on CIC and ToN. E5 and E6 train on ToN and test on CIC and UNSW. Seeds 11, 22 and 42 reuse the V7 source groups and matched 20,000 target rows. E1 and E2 have distinct CIC snapshots.

The domain classifier separates source and target with mean AUROC 0.962. This is evidence of shift, not proof of its cause. Diagnostics include KS, Wasserstein, JS, PSI on transformed features and RBF MMD squared on 512 rows per side. V8 primary predictions exceed 95% in one class on six runs. E1 recall averages 0.46%. Lower false alarms therefore do not establish improvement. Error slices use directionality and zero duration because the caches contain binary labels only."""),
('FEATURE_COMPATIBILITY','What the datasets share','features',"t.groupby('feature')[['score','kept']].mean()",[], """F3 measures duration in seconds and packet counts by direction. F6 and F11 add deterministic transforms. All use source medians and signed logs. FStable ranks mean source tree importance minus its standard deviation over four chunks and rejects absolute Spearman correlation above 0.85. A separate ablation appends missingness indicators. The source-only objective weights balanced accuracy, macro F1, recall, specificity and one minus calibration error by 30%, 25%, 20%, 15% and 10%.

The audit reuses project mappings, row alignment and quality tables. Protocol identity and byte measurement layers remain unresolved. Timing summaries, states and flags lack a verified common contract. No new independent measurement qualified. No raw archive reconstruction was performed. The local UNSW and alternate TON-IOT archives fail standard ZIP recognition. Results use existing caches."""),
('CLASSIFIER_COMPARISON','Strict source-only transfer','grid',"t.pivot_table(index='model',columns='features',values='balanced')",[3,4],"""Ten models across three feature sets give 540 target evaluations. The primary F3 Extra Trees model uses 40 balanced trees with minimum leaf size eight and depth 12. Platt calibration uses the source calibration split. The source selection split maximises recall minus FPR subject to FPR at most 10%. Transfer labels never choose the classifier. Vote averages eight calibrated probabilities. Stack fits logistic regression on eight raw outputs using source calibration rows. Some MLP fits reached 80 iterations. Five calibration variants are compared separately at 0.5.

Mean primary balanced accuracy rises from 48.94% to 50.23%. False positives fall from 54.70% to 24.48% while recall falls from 52.58% to 24.95%. Even the highest retrospective grid mean is only 52.01%. No configuration meets the initial 65% balanced accuracy goal on average."""),
('DOMAIN_GENERALISATION','Separate transfer protocols','adapt',"t.groupby('method')[['balanced','recall','fpr']].mean()",[5],"""Protocol B pools two source datasets for each held-out target and seed. Mean balanced accuracy is 50.50% versus 50.74% for its single-source control. Protocol C uses up to 10,000 unlabeled adaptation rows with target evaluation groups excluded. Methods align covariance, standardise domains, estimate importance weights, use linear transfer component analysis or project away the mean difference. These controls use raw probability at 0.5. Importance weighting reaches 52.29% balanced accuracy with 46.24% false alarms. The protocols have different information and operating points."""),
('GAP2_RISK_FUSION','Gap 2 · Error ranking','risks',"t.groupby('method')[['auc','aurc','capture','collapsed']].mean()",[6,7],"""All scores rank identical primary errors. U1–U3 are entropy, margin uncertainty and forest disagreement. D1–D4 are robust Mahalanobis, neighbour distance, Isolation Forest and local outlier factor. C captures calibration and vote differences, Q flags validity and missingness. U, D, V and combinations are ablations. RF0 reuses historical weights and distance with new entropy and validity. V6 uses the archived score. RF1–RF8 compare equal, constrained, logistic, forest, boosting, median rank, class-specific and ensemble fusion. Risk fitting uses four-fold grouped out-of-fold predictions with a separate reference subset. Calibration and threshold are source-only.

AURC averages cumulative error from lowest to highest score with seeded tie breaking. Capture is the error share in the highest-risk fifth. RF8 worsens mean AURC from 0.596 to 0.639. Its error AUROC is 0.440. Fusion remains unsupported."""),
('GAP3_SELECTIVE_PREDICTION','Gap 3 · The limits of review','policies',"t[t.requested==.8].groupby(['mode','policy'])[['coverage','auto_recall','fpr','overall_fpr']].mean()",[8,9,10],"""P0 repeats automatic predictions. P1 and P2 use archived V6 and reconstructed V7 rankings on V8 decisions. P3–P9 use entropy, ensemble risk, class-conditional risk, a benign cost multiplier, conformal ambiguity, source-constrained selection and combined scores. Split-conformal sets are measured separately with no transfer guarantee. Rank mode uses unlabeled target order. Frozen mode uses source quantiles. Mandatory referrals and ties change realised coverage. P8 uses the selected penalty. The exact constrained cutoffs and infeasible settings are in constraints.csv.

At nominal 80% rank coverage P8 raises automatic recall from 19.35% to 24.95% versus P1. Accepted FPR rises from 24.55% to 30.76%. Only five runs sustain both 10% FPR and 80% coverage at the source-selected cutoff. Referrals never count as detections."""),
('GAP4_ROBUSTNESS','Gap 4 · Measurement checks','quality',"t.groupby('condition')[['balanced','recall','fpr','flags','consistency']].mean()",[11],"""Q0 is clean. Q1–3 use uniform duration jitter of ±1%, ±5% and ±10%. Q4 masks about 5% of durations. Q5 masks a block of backward counts. Q6–8 round to centiseconds, round to milliseconds and truncate to milliseconds as an exporter proxy. Q9 deduplicates repeated event IDs. Q10 checks inconsistent totals outside F3. Q11 combines jitter, rounding, masking and inconsistent totals. Metrics include flagged records after source median imputation.

The 216 cells have no numerical failures. Worst mild-noise losses stay under 0.08 percentage points for balanced accuracy and 0.04 for recall. Stability of a weak classifier does not establish useful detection. These tests do not resolve the original black-box hypothesis."""),
('GAP5_SHAP_RELIABILITY','Gap 5 · Pair selection changes the answer','stability',"t[(t['sample']==500)&(t.method=='exact')].groupby('pair')[['matched','reuse','distance','cosine','top1']].mean()",[12,13],"""F3 explanations use all eight coalitions with 12 empirical background rows. A second background checks consistency. Tree-path SHAP explains F3, F6 and F11 forest probabilities before calibration. Attribution sums represent semantic groups. Repeated sample sizes 100, 250 and 500 are nested. The largest panel contains 9,000 row evaluations across 18 runs. Top-three overlap is trivial for F3, so top-one agreement is used. Sanity checks include shuffled training labels, local ridge, permutation importance and median replacement.

Nearest matching averages cosine 0.833 versus 0.516 for greedy unique matching. Distances also change. Restricted matching uses the 95th percentile source neighbour radius. Label matching is retrospective only. Numerical reconstruction error stays below 3e-13. ERS uses rescaled cosine, top-one overlap, rank, path agreement and background agreement. Variants 0 and 1 are original weights and equal weights, 2–6 single components and 7–11 leave-one-out. The source-trained logistic score averages AUROC 0.589 for predicting agreement with the largest median-replacement effect. This proxy does not establish explanation correctness."""),
('STATISTICAL_VALIDATION','What the evidence supports','statistics/tests','t',[], """Exploratory two-sided Wilcoxon and all 64 sign flips compare direction means. Holm correction covers four contrasts. Positive gain favours the candidate. Intervals resample directions and nested seeds 10,000 times. Sensitivity tables omit one source or target at a time. Shared benchmarks make directions dependent. No adjusted result reaches 0.05. The noise difference test cannot demonstrate equivalence."""),
('LIMITATIONS','Limits of the evidence','external_validation/inventory','t',[], """No independent sites or new compatible benchmark were available. The ZIP inventory lists local files, not independent studies. No external confirmation is claimed. The cached cohort lacks aligned attack families. No independent byte or protocol fields were added. Thresholds and source constraints transfer poorly. Conclusions are limited to these sampled benchmark runs."""),
('RESEARCH_CONTRIBUTIONS','Decision for each research gap','V8_FINAL_COMPLETION_MATRIX','t',[], """V8 isolates ranking from classifier changes, tracks source constraints on target traffic and quantifies how matching changes explanations. The evidence leaves all four claims open. Further confirmation needs independent measurements and new sites. Retain V7 as a comparison and avoid deploying the V8 operating point.""")]

