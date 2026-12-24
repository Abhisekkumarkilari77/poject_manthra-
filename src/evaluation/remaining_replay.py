"""Offline evaluation on the sealed and V3 six-feature forests."""
import copy
import json
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from results.v3.common_v3_loader import ROOT, iter_all_18_bundles, sha256_file
from src.attacks.attack_evaluation import paired_robustness_metrics, recompute_derived
from src.defense.risk_fusion import aurc, calibrate_weights_and_tau
from src.defense.selective_gate import compare_selective_methods, evaluate_selective
from src.evaluation.ablation import ABLATIONS, collapse_diagnostics
from src.explainability.reliability import (
    explanation_reliability_by_correctness, model_randomisation_cosine,
    numerical_additivity, topk,
)


def groups(frame):
    return pd.util.hash_pandas_object(frame, index=False).to_numpy()


def provenance(exp, seed, bundle):
    tag = f"{exp}_s{seed}"
    if "lineage" in bundle:
        identity = bundle["lineage"].copy()
        folder = ROOT / "results/runs/gap_evidence" / tag / identity["run_id"]
        audit = folder / "records" / f"{tag}_leakage_audit.json"
    else:
        folder = ROOT / "results/v3/gap1/runs" / tag
        audit = folder / "leakage_audit.json"
        meta = json.loads((folder / "model/metadata.json").read_text())
        if (meta["experiment"], meta["seed"]) != (exp, seed):
            raise ValueError(f"Wrong model metadata for {tag}")
        identity = dict(run_id=tag, data_mode="real",
                        model_hash=sha256_file(folder / "model/rf.joblib"),
                        feature_mapping_hash=sha256_file(ROOT / "configs/feature_mapping.yaml"))
    record = json.loads(audit.read_text())
    parts = [set(groups(bundle[key].raw)) for key in ("s_train", "s_cal", "s_val", "s_fval")]
    return dict(identity, experiment=exp, seed=seed, leakage_audit_sha256=sha256_file(audit),
                leakage_passed=record["passed"] is True and record["violations"] == [],
                source_groups_disjoint=all(a.isdisjoint(b) for a, b in combinations(parts, 2)))


def risks(sel, src, test, tgt, seed):
    train, target = [np.column_stack([d[k] for k in "UDV"]) for d in (src, tgt)]
    correct = src["label"] == sel.y
    valid = ~src["hard_invalid"]
    eligible = ~tgt["hard_invalid"]
    scores = {}
    for name, active in ABLATIONS.items():
        weights = (1/3,) * 3 if name == "A8_equal_weight" else calibrate_weights_and_tau(
            *train.T, src["hard_invalid"], correct, sel, active=active,
            target_coverage=0.8, step=0.1)["weights"]
        scores[name] = target @ weights
    _, idx, counts = np.unique(groups(sel.raw.astype(float).round(6)), return_inverse=True,
                               return_counts=True)
    weight = 1 / counts[idx]
    model = LogisticRegression(max_iter=1000, random_state=seed)
    model.fit(train[valid], ~correct[valid], sample_weight=(weight / weight.mean())[valid])
    scores["logistic_group"] = model.predict_proba(target)[:, 1]
    outcome = (test.y == tgt["label"])[eligible]
    return [dict(method=name, aurc=aurc(outcome, score[eligible]),
                 **collapse_diagnostics(score[eligible])) for name, score in scores.items()]


def diagnostics(y, d, threshold, seed):
    risk = d["R"]
    hard = d["hard_invalid"]
    valid = np.flatnonzero(~hard)
    order = np.lexsort((np.random.default_rng(seed).random(len(valid)), risk[valid]))
    fixed = np.zeros(len(y), dtype=bool)
    fixed[valid[order[:round(.8 * len(y))]]] = True
    tau = np.quantile(risk[valid], .8)
    for mode, mask in (("fixed_80", fixed), ("adaptive_q80", (risk <= tau) & ~hard)):
        metrics = evaluate_selective(y, d["p"], (~mask).astype(float), hard, 0, threshold)
        yield dict(method="qacs_three_signal", target_coverage=.8, mode=mode,
                   target_threshold=risk[fixed].max() if mode == "fixed_80" else tau, **metrics)


def valid_rows(system, raw):
    violation, hard = system.val.score(raw)
    return ~hard & (violation == 0)


def noise_pairs(system, test, rng, count):
    ids = rng.permutation(np.flatnonzero(valid_rows(system, test.raw)))[:count * 4]
    frame = test.raw.iloc[ids].copy()
    frame["flow_duration_s"] *= rng.normal(1, .05, len(ids))
    noisy = recompute_derived(frame)
    keep = np.flatnonzero(valid_rows(system, noisy) &
                          (noisy.flow_duration_s != test.raw.iloc[ids].flow_duration_s).to_numpy())[:count]
    return ids[keep], noisy.iloc[keep]


def quality(clean, noisy, y, ids):
    if len(np.unique(ids)) != len(ids) or set(np.unique(y)) != {0, 1}:
        raise ValueError("Expected distinct matched flows with both classes")
    metrics = paired_robustness_metrics(clean, noisy, y)
    result = dict(condition="small_noise", matched_pairs=len(ids), paired=True, valid_only=True)
    for key, name in (("balanced_loss", "balanced_accuracy_loss"),
                      ("recall_loss", "attack_recall_loss"), ("fpr_gain", "fpr_increase")):
        for suffix in ("", "_ci95_upper"):
            result[key + suffix] = metrics[name + suffix]
    return result


def explain(bundle, cohorts, seed, minimum):
    import shap
    system = bundle["system"]
    rf = system.clf
    rng = np.random.default_rng(seed + 1009)
    train = bundle["s_train"].X
    bg = train[rng.choice(len(train), 8, replace=False)].astype(float)
    random_rf = copy.deepcopy(rf)
    for estimator in random_rf.estimators_:
        tree = estimator.tree_
        leaves = np.flatnonzero(tree.children_left == -1)
        tree.value[leaves] = tree.value[rng.permutation(leaves)]
    original, randomized = [shap.TreeExplainer(m, data=bg, feature_perturbation="interventional")
                            for m in (rf, random_rf)]
    for condition, (ids, raw, labels) in cohorts.items():
        if not len(ids) or len(set(ids)) != len(raw) or len(raw) != len(labels):
            raise ValueError(f"Missing or repeated flow in {condition}")
        X = np.asarray(system.pre.transform(raw), dtype=float)
        unique, inv = np.unique(X, axis=0, return_inverse=True)
        phi, control = [e.shap_values(unique, check_additivity=False)[:, :, 1][inv.ravel()]
                        for e in (original, randomized)]
        p = rf.predict_proba(X)[:, 1]
        masked = X.copy()
        cols = topk(phi, 3)
        masked[np.arange(len(X))[:, None], cols] = bg.mean(axis=0)[cols]
        fidelity = np.abs(p - rf.predict_proba(masked)[:, 1])
        calibrated = system.cal.predict(p) if system.cal is not None else p
        correct = (calibrated >= system.cfg.threshold) == labels
        yield (dict(condition=condition, matched_pairs=len(ids), independent_pairs=len(set(ids)),
                    invalid_pair_count=0, condition_status="complete" if len(ids) >= minimum
                    else "insufficient_samples"),
               dict(condition=condition, shap_version=shap.__version__, background=len(bg),
                    n_correct=int(correct.sum()), n_incorrect=int((~correct).sum()),
                    **numerical_additivity(p, np.full(len(p), original.expected_value[1]), phi),
                    **model_randomisation_cosine(phi, control),
                    **explanation_reliability_by_correctness(correct, fidelity)))


def replay(config, output):
    archive = ROOT / "results/v3/gap4_ext/phase3/attack_flow_results_6dir.csv"
    flows = pd.read_csv(archive, float_precision="round_trip")
    tables = {name: [] for name in ("risk_evidence", "selective_results", "robustness_quality",
                                    "shap_pair_counts", "shap_reliability", "target_diagnostics")}
    n = config["gap5"]["minimum_independent_pairs_per_condition"]
    for exp, source, target, seed, bundle, test in iter_all_18_bundles():
        print(exp, seed, flush=True)
        identity = dict(provenance(exp, seed, bundle), source=source, target=target)
        system, sel = bundle["system"], bundle["s_val"]
        src, d = system.decide(sel.raw), system.decide(test.raw)
        threshold = system.cfg.threshold
        rng = np.random.default_rng(seed)
        ids, noisy = noise_pairs(system, test, rng, max(n, config["gap4"]["minimum_matched_pairs"]))
        q = quality(d["label"][ids], system.decide(noisy)["label"], test.y[ids], ids)
        subset = flows.loc[(flows.experiment == exp) & (flows.seed == seed)
                           & flows.perturbation_valid.eq(True) & flows.data_mode.eq("real")
                           & flows.model_hash.eq(identity["model_hash"])]
        subset = subset.loc[valid_rows(system, subset[list(test.raw)])].drop_duplicates("orig_flow_id")
        adv_ids = subset.orig_flow_id.to_numpy(dtype=int)
        if not np.isin(adv_ids, np.flatnonzero(test.y == 1)).all():
            raise ValueError("Archived target IDs disagree with test cohort")
        val = bundle["s_fval"]
        vi = rng.choice(np.flatnonzero(valid_rows(system, val.raw)), n, replace=False)
        ti = rng.choice(len(test.y), n, replace=False)
        cohorts = dict(clean_source=(vi, val.raw.iloc[vi], val.y[vi]),
                       small_noise=(ids, noisy, test.y[ids]),
                       cross_benchmark=(ti, test.raw.iloc[ti], test.y[ti]),
                       valid_adversarial=(adv_ids, subset[list(test.raw)], test.y[adv_ids]))
        rows = dict(risk_evidence=risks(sel, src, test, d, seed), robustness_quality=[q],
                    selective_results=compare_selective_methods(
                        test.y, d["p"], d["U"], d["R"], d["hard_invalid"],
                        config["gap3"]["coverages"], threshold, src["U"], src["R"], src["hard_invalid"]),
                    target_diagnostics=list(diagnostics(test.y, d, threshold, seed)))
        rows["shap_pair_counts"], rows["shap_reliability"] = zip(*explain(bundle, cohorts, seed, n))
        for name, batch in rows.items():
            tables[name].extend(dict(identity, **row) for row in batch)
        print("completed", exp, seed, flush=True)
    output.mkdir(parents=True, exist_ok=True)
    for name, records in tables.items():
        pd.DataFrame(records).to_csv(output / f"{name}.csv", index=False)
