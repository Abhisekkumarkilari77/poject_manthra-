"""Quick synthetic end-to-end smoke test (single E1 pair)."""
import sys
sys.path.insert(0, ".")

from src.data.synthetic import generate_synthetic_datasets
from src.data.feature_mapping import load_mapping, resolve_common_features, harmonise, make_labels
from src.data.preprocessing import build_source, apply_target
from src.defense.uncertainty import uncertainty
from src.defense.domain_score import KNNDomainScore
from src.defense.constraints import ConstraintValidator
from src.defense.risk_fusion import calibrate_weights_and_tau
from src.defense.selective_gate import evaluate_selective
from src.models.calibration import ProbCalibrator
from src.evaluation.metrics import classification_metrics
from sklearn.ensemble import RandomForestClassifier
import numpy as np

raw = generate_synthetic_datasets(n_per_ds=800, seed=42)
mp = load_mapping("configs/feature_mapping.yaml")
feats = resolve_common_features(mp, ["cic", "unsw", "ton"], allow_unverified=True)
print(f"Active features: {feats}")

Xs = harmonise(raw["cic"], "cic", mp, feats)
ys = make_labels(raw["cic"], "cic", mp)
Xt = harmonise(raw["unsw"], "unsw", mp, feats)
yt = make_labels(raw["unsw"], "unsw", mp)

num_cols = [c for c in Xs.columns if c != "protocol"]
cat_cols = ["protocol"]
pipe, s_train, s_val = build_source(Xs, ys, num_cols, cat_cols, seed=42, save_dir=None)

rf = RandomForestClassifier(
    n_estimators=50, max_depth=10, random_state=42, class_weight="balanced"
).fit(s_train.X, s_train.y)
cal = ProbCalibrator("isotonic").fit(rf.predict_proba(s_val.X)[:, 1], s_val.y, s_val, legacy=True)
dom = KNNDomainScore(k=5, max_ref=5000, seed=42).fit(s_train, s_val)
vc = ConstraintValidator("configs/constraints.yaml")

p_val = cal.predict(rf.predict_proba(s_val.X)[:, 1])
U_v = uncertainty(p_val)
D_v = dom.score(s_val.X)
V_v, hard_v = vc.score(s_val.raw)
correct_v = (p_val >= 0.5).astype(int) == s_val.y
rcal = calibrate_weights_and_tau(U_v, D_v, V_v, hard_v, correct_v, s_val, step=0.2)
print(f"Risk: wu={rcal['weights'][0]:.2f} wd={rcal['weights'][1]:.2f} wv={rcal['weights'][2]:.2f} tau={rcal['tau']:.3f}")

t_test = apply_target(pipe, Xt, yt, tag="unsw")
p_tgt = cal.predict(rf.predict_proba(t_test.X)[:, 1])
U_t = uncertainty(p_tgt)
D_t = dom.score(t_test.X)
V_t, hard_t = vc.score(t_test.raw)
w = rcal["weights"]
R_t = w[0] * U_t + w[1] * D_t + w[2] * V_t

m = classification_metrics(t_test.y, p_tgt)
sel = evaluate_selective(t_test.y, p_tgt, R_t, hard_t, rcal["tau"])
print(f"E1 (cic->unsw) synthetic smoke:")
print(f"  Macro-F1     = {m['macro_f1']:.3f}")
print(f"  Attack-Recall= {m['attack_recall']:.3f}")
print(f"  FPR          = {m['fpr']:.3f}")
print(f"  Coverage     = {sel['coverage']:.3f}")
print(f"  Sel-Risk     = {sel['selective_risk']:.3f}")
print(f"  FPR-accepted = {sel['fpr_accepted']:.3f}")
print("PIPELINE OK")
