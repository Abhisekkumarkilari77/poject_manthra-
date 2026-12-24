"""Build only the frozen inputs required by Gaps 2, 3 and 5."""
import os
import sys
import json
from pathlib import Path

for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from src.evaluation.remaining_replay import iter_all_18_bundles, provenance, valid_rows
from src.hybrid.data import digest
from src.defense.pca_consistency import BenignPCAConsistency
from src.explainability.cohort_builder import sample_mixed_cohort
from src.explainability.reliability import topk, numerical_additivity
from src.explainability.conditional_separation import separation_estimate
from src.explainability.normalized_fidelity import compute_deletion_metrics

OUT = ROOT / "results/proposed_gaps/replay"


def explain(bundle, test, seed):
    import shap

    system = bundle["system"]
    rf = system.clf
    rf.n_jobs = 1
    train = bundle["s_train"]
    rng = np.random.default_rng(seed + 301)
    # Equal class support prevents the deletion background inheriting source imbalance.
    refs = np.vstack(
        [
            train.X[rng.choice(np.flatnonzero(train.y == c), 8, replace=False)]
            for c in (0, 1)
        ]
    )
    valid = np.flatnonzero(valid_rows(system, test.raw))
    local, _ = sample_mixed_cohort(test.y[valid], 500, seed)
    ids = valid[local]
    if len(np.unique(ids)) != 500:
        raise ValueError("Insufficient unique mixed cohort")
    x = np.asarray(system.pre.transform(test.raw.iloc[ids]), float)
    unique, inv = np.unique(x, axis=0, return_inverse=True)
    expl = shap.TreeExplainer(rf, feature_perturbation="tree_path_dependent")
    sv = expl.shap_values(unique, check_additivity=False)
    phi = np.asarray(sv[1] if isinstance(sv, list) else sv[:, :, 1])[inv.ravel()]
    raw = rf.predict_proba(x)[:, 1]

    def calibrated(p):
        return system.cal.predict(p) if system.cal is not None else p

    p = calibrated(raw)
    pred = (p >= system.cfg.threshold).astype(int)
    cols = topk(phi, 3)
    backgrounds = np.vstack((np.asarray(train.X, float).mean(0), refs))
    masked = np.broadcast_to(x, (len(backgrounds), *x.shape)).copy()
    masked[:, np.arange(len(x))[:, None], cols] = backgrounds[:, cols]
    probs = calibrated(rf.predict_proba(masked.reshape(-1, x.shape[1]))[:, 1]).reshape(
        len(backgrounds), -1
    )
    stats = numerical_additivity(raw, np.full(len(x), expl.expected_value[1]), phi)
    details = dict(
        ids=ids,
        phi=phi,
        raw=raw,
        probability=p,
        prediction=pred,
        masked=probs,
        labels=test.y[ids],
    )
    for name, ref in (("mean", probs[0]), ("balanced", probs[1:].mean(0))):
        score = compute_deletion_metrics(p, ref, pred)["fidelity_signed"]
        sep = separation_estimate(score, pred == test.y[ids])
        stats[name + "_separation"] = sep["separation"]
        stats.update(
            n_correct=sep["n_correct"],
            n_incorrect=sep["n_incorrect"],
            unique_rows=len(ids),
        )
    return details, stats


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    inventory = pd.read_csv(
        ROOT / "results/v4/reassessment/tables/run_inventory.csv"
    ).set_index(["experiment", "seed"])
    for exp, _, _, seed, b, test in iter_all_18_bundles():
        tag = f"{exp}_s{seed}"
        meta = inventory.loc[exp, seed]
        cache = ROOT / f"results/v4/reassessment/cache/{tag}.npz"
        if (
            digest(cache) != meta.cache_sha256
            or digest(ROOT / meta.model_path) != meta.model_sha256
        ):
            raise ValueError("Historical artifact changed: " + tag)
        identity = provenance(exp, seed, b)
        if (
            not identity["leakage_passed"]
            or identity["model_hash"] != meta.model_sha256
        ):
            raise ValueError("Unverified source: " + tag)
        path = OUT / (tag + ".npz")
        report = OUT / (tag + ".json")
        signature = [
            digest(Path(__file__)),
            meta.cache_sha256,
            meta.model_sha256,
            identity["leakage_audit_sha256"],
        ]
        if path.exists() and report.exists():
            previous = json.loads(report.read_text())
            if previous["signature"] == signature and previous["digest"] == digest(
                path
            ):
                continue
        print("Preparing", tag, flush=True)
        train, cal, val = b["s_train"], b["s_cal"], b["s_val"]
        with np.load(cache) as f:
            for name, split in (("selection", val), ("target", test)):
                if not np.array_equal(f[name + "_y"], split.y):
                    raise ValueError("Unpaired rows for " + tag)
        pca = BenignPCAConsistency(3).fit(train.X[train.y == 0], cal.X[cal.y == 0])
        details, stats = explain(b, test, seed)
        np.savez_compressed(
            path, selection_v=pca.score(val.X), target_v=pca.score(test.X), **details
        )
        report.write_text(
            json.dumps(
                dict(
                    identity=identity,
                    signature=signature,
                    digest=digest(path),
                    shap=stats,
                ),
                indent=2,
                default=str,
            )
        )
        print(tag, stats, flush=True)


if __name__ == "__main__":
    prepare()
