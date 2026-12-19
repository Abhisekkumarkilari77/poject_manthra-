"""Same-domain measurement noise, SHAP reliability and explanation cost."""
import sys, json, hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'gap6'))
from run_v3_gap6 import eval_strategy, RFShap, choose_tau_e, np, pd
from run_within_preflight_and_g1_to_g3 import ROOT, OUT, DATASETS, load_system_and_splits, FEATURE_COLS
from src.qacs import QACSIDS
from src.defense.constraints import ConstraintValidator
from src.defense.uncertainty import uncertainty
from src.explainability.reliability import stability, consistency, deletion_fidelity, overlap_at_k
from sklearn.metrics import f1_score

def measure(name, seed, info):
    path = ROOT/info['model_path']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==info['model_sha256']
    obj,train,_,val,test,y = load_system_and_splits(path,*DATASETS[name][:2],seed)
    system = QACSIDS(obj.pre,obj.clf,obj.cal,uncertainty,obj.dom,
                     ConstraintValidator(str(ROOT/'configs/constraints.yaml')),obj.cfg)
    rng = np.random.default_rng(seed*100+6)
    pick = np.sort(rng.choice(len(test),200,replace=False))
    raw = test.iloc[pick].reset_index(drop=True)
    transform = lambda frame: np.asarray(obj.pre.transform(frame),dtype=np.float32)
    key = dict(dataset=name,seed=seed,n=200)
    timing = []
    if '--noise-only' in sys.argv:
        order = list(range(4))
        rng.shuffle(order)
    else:
        X = transform(raw)
        exp = RFShap(obj.clf,transform(train.raw),max_bg=50,seed=seed,feature_names=list(raw.columns))
        bg = exp.bg.mean(axis=0)
        sel = system.decide(val.raw)
        tau = choose_tau_e(sel['R'],sel['hard_invalid'],val,budget=.2)
        dec = system.decide(raw)
        valid = ~dec['hard_invalid'] & np.isfinite(dec['R'])
        q = np.quantile(dec['R'][valid],.8)
        masks = dict(always_on=np.ones(200,bool),event_triggered=~dec['accept'],
                     risk_triggered_frozen=(dec['R']>tau)|~dec['accept'],
                     risk_triggered_adaptive_q80=~valid|(dec['R']>q))
        for strategy in rng.permutation(list(masks)):
            timing.append(dict(**key,strategy=strategy,**eval_strategy(system,exp,raw,X,masks[strategy],bg,seed)))
        print(name,seed,'timed',flush=True)
    noise,shap = [],[]
    jitter = rng.uniform(-1,1,len(raw))
    for level in (0,.01,.05,.10):
        sample = raw.copy()
        sample[FEATURE_COLS[0]] = raw[FEATURE_COLS[0]]*(1+level*jitter)
        d = system.decide(sample)
        if level == 0:
            dec = d  # compare against the same floating-point representation
        labels = d['label']
        row = dict(**key,jitter_pct=level*100)
        noise.append(dict(**row,accuracy=np.mean(labels==y[pick]),macro_f1=f1_score(y[pick],labels,average='macro'),
                          label_change=np.mean(labels!=dec['label']),coverage=d['accept'].mean(),
                          gate_change=np.mean(d['accept']!=dec['accept'])))
        if '--noise-only' in sys.argv:
            continue
        Z = transform(sample)
        phi = exp.phi(Z)
        fid = deletion_fidelity(obj.clf,Z,phi,bg,k=3,seed=seed)['fidelity_gap']
        if not level:
            ref,base = phi,fid
        shap.append(dict(**row,**stability(ref,phi,k=3),overlap5=overlap_at_k(ref,phi,5).mean(),
                         consistency=consistency(Z,phi),fidelity_gap=fid,degradation=base-fid))
    return noise,shap,timing

if __name__=='__main__':
    print(FEATURE_COLS,flush=True)
    rows = [[],[],[]]
    for ident,info in json.loads((OUT/'manifests/preflight_within.json').read_text())['models'].items():
        name = ident.rsplit('_s',1)[0]
        print(ident,flush=True)
        for dest,batch in zip(rows,measure(name,info['seed'],info)):
            dest.extend(batch)
    for tag,data in zip(['sensor_noise','shap_noise','explanation_cost'],rows):
        if not data and '--noise-only' in sys.argv:
            continue
        assert len(data)==36
        pd.DataFrame(data).to_csv(OUT/f'tables/within_{tag}.csv',index=False)
