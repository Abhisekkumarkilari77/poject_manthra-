"""Audit frozen mixed cohorts. sklearn RF raw output already represents probability."""
from pathlib import Path
import sys
import json
import hashlib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation.remaining_replay import iter_all_18_bundles
from src.explainability.reliability import topk
from src.explainability.conditional_separation import separation_estimate
from src.explainability.normalized_fidelity import compute_deletion_metrics

OUT = ROOT / "results/tables/remediated_gaps_v2"


def background(train, seed):
    rng = np.random.default_rng(seed)
    ids = np.concatenate([rng.choice(np.flatnonzero(train.y == c), 100, replace=False)
                          for c in (0, 1)])
    return np.asarray(train.X)[ids], ids


def rmse(phi, base, raw):
    return float(np.sqrt(np.mean((phi.sum(1) + base - raw)**2)))


def cosine(a, b):
    return (a*b).sum(1) / np.maximum(np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1), 1e-12)


def explain(model, data, mode, output, x):
    import shap
    masker = None if data is None else shap.maskers.Independent(data, max_samples=200)
    expl = shap.TreeExplainer(model, data=masker, model_output=output, feature_perturbation=mode)
    if masker is not None:
        assert len(expl.data) == 200
    u, inv = np.unique(x, axis=0, return_inverse=True)
    sv = expl.shap_values(u, check_additivity=False)
    phi = sv[1] if isinstance(sv, list) else sv[:, :, 1]
    return phi[inv.ravel()], float(expl.expected_value[1])


def audit_bundle(exp, seed, bundle, test):
    train, system = bundle["s_train"], bundle["system"]
    bg, ids = background(train, seed)
    rng = np.random.default_rng(seed)
    rf = system.clf
    rf.n_jobs = 1
    with np.load(ROOT / f"results/proposed_gaps/replay/{exp}_s{seed}.npz") as cache:
        ix, p, pred, y = (cache[k] for k in ("ids","probability","prediction","labels"))
        x = np.asarray(system.pre.transform(test.raw.iloc[ix]), float)
        raw = rf.predict_proba(x)[:, 1]
        np.testing.assert_allclose(raw, cache["raw"], atol=1e-12)
        np.testing.assert_array_equal(y, test.y[ix])
        assert len(np.unique(ix)) == 500
    perm = RandomForestClassifier(n_estimators=40, max_depth=10, random_state=seed+777,
                                  n_jobs=2).fit(train.X, rng.permutation(train.y))
    mean = np.asarray(train.X, float).mean(0)
    perturbed = x[:100] + rng.normal(0, .02, x[:100].shape)
    random_order = rng.random(x.shape).argsort(axis=1)
    rows, curves = [], []
    for mode, data in (("tree_path_dependent", None), ("interventional", bg)):
        for output in ("raw", "probability"):
            key = dict(experiment=exp, seed=seed, model_output=output, feature_perturbation=mode)
            if data is None and output == "probability":
                rows.append(dict(**key, status="UNSUPPORTED_BY_TREESHAP"))
                continue
            full, base = explain(rf, data, mode, output, np.vstack([x, perturbed]))
            phi = full[:500]
            error = rmse(phi, base, raw)
            shuffled, _ = explain(perm, data, mode, output, x[:100])
            sanity = cosine(abs(phi[:100]), abs(shuffled)).mean()
            stab = cosine(phi[:100], full[500:])
            for name, order in (("shap", topk(phi, 3)), ("random", random_order)):
                for k in range(4):
                    mask = np.zeros_like(x, bool)
                    mask[np.arange(len(x))[:,None], order[:,:k]] = True
                    for action, changed in (("delete",mask), ("insert",~mask)):
                        prob = rf.predict_proba(np.where(changed, mean, x))[:,1]
                        cal = system.cal.predict(prob) if system.cal is not None else prob
                        drop = compute_deletion_metrics(p, cal, pred)["fidelity_signed"]
                        curves.append(dict(**key, ranking=name, action=action, k=k,
                                           average_precision=average_precision_score(y,cal),
                                           mean_score_drop=drop.mean()))
                        if name == "shap" and action == "delete" and k == 3:
                            sep = separation_estimate(drop, pred == y, min_support=20)["separation"]
            rows.append(dict(**key, status="EVALUATED", additivity_rmse=error, sanity_cos=sanity,
                             stability_mean_cos=stab.mean(), low_stability_frac_lt_070=(stab<.7).mean(),
                             cal_signed_sep=sep, passes_sep_005=sep>=.05, n=500,
                             background_n=0 if data is None else len(ids),
                             background_indices_sha256=None if data is None else hashlib.sha256(ids.tobytes()).hexdigest()))
            print(key, error, sep, flush=True)
    return rows, curves


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    rows, curves = [], []
    for exp, _, _, seed, bundle, test in iter_all_18_bundles():
        r, c = audit_bundle(exp, seed, bundle, test)
        rows.extend(r)
        curves.extend(c)
        pd.DataFrame(rows).to_csv(OUT/"gap5_v2_ablation.csv", index=False)
        pd.DataFrame(curves).to_csv(OUT/"gap5_v2_audit_details.csv", index=False)
    df = pd.DataFrame(rows)
    assert len(df) == 72
    summary = df.groupby(["model_output","feature_perturbation","status"]).agg(
        max_rmse=("additivity_rmse","max"), max_sanity_cos=("sanity_cos","max"),
        sep_passes=("passes_sep_005","sum"), n=("additivity_rmse","count")).reset_index()
    result = dict(gap=5, status="partially_filled", best_cell_sep_passes=int(summary.sep_passes.max()),
                  cells=json.loads(summary.to_json(orient="records",double_precision=15)),
                  sanity_control="40 trees depth 10, 100 rows, absolute cosine",
                  additivity_limit=1e-10, max_rmse=df.additivity_rmse.max())
    (OUT/"gap5_v2_gate.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
