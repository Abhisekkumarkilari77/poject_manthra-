"""Paired checks on the frozen UNSW development classifier at its source thresholds."""
import json
import time
import numpy as np
import pandas as pd
from sklearn.base import clone
from threadpoolctl import threadpool_limits
import shap
from scripts.v9_unsw_development import split, train_model
from scripts.v9_development import view, metrics
from scripts.v9_regression import explain
from scripts.v9_integrity import OUT, digest
from src.explainability.conditional_separation import separation_estimate
from src.explainability.normalized_fidelity import compute_deletion_metrics


def perturb(d, seed):
    rng = np.random.default_rng(seed)
    t = d.copy()
    clock = rng.uniform(0.99, 1.01, len(t))
    for col in t:
        if col.endswith("_ms") and col != "first_seen_ms":
            t[col] = d[col] * clock
    return t


def batch_cached(tree, x):
    # This cache is confined to a single explainer call and cannot cross model or background.
    unique, inv = np.unique(x, axis=0, return_inverse=True)
    result = tree.shap_values(unique, check_additivity=False)[:, :, 1]
    return result[inv.reshape(-1)]


def run():
    frames = split()
    train = pd.concat(frames[:4], ignore_index=True)
    noise = []
    explain_rows = []
    bootstrap = []
    with threadpool_limits(limits=1):
        for seed in [11, 22, 42]:
            freeze = json.loads((OUT / f"unsw_freeze_{seed}.json").read_text())
            if digest(OUT / "unsw_split.json") != freeze["split_sha256"]:
                raise ValueError("Partition drift")
            _, tree, cal = train_model(train, frames[4], seed)
            np.testing.assert_allclose(cal.coef_, freeze["calibrator"][0], atol=1e-12)

            def predict(x):
                return cal.predict_proba(tree.predict_proba(x)[:, 1:2])[:, 1]

            cut = freeze["cuts"]["0.05"]
            trigger_cut = np.quantile(abs(predict(view(frames[5])) - cut), 0.25)
            for num, d in zip([15, 16], frames[6:]):
                frozen = pd.read_parquet(OUT / f"unsw_dev_{num}_{seed}.parquet")
                y = d.label.to_numpy()
                p = predict(view(d))
                np.testing.assert_array_equal(frozen.flow_id, d.flow_id)
                np.testing.assert_array_equal(frozen.y, y)
                np.testing.assert_allclose(frozen.p, p, rtol=0, atol=1e-12)
                noisy = predict(view(perturb(d, seed + num)))
                for threshold in sorted(set(freeze["cuts"].values()) | {0.5}):
                    for proto in ["all", 6, 17]:
                        mask = (
                            np.ones(len(y), bool)
                            if proto == "all"
                            else d.protocol.to_numpy() == proto
                        )
                        row = dict(
                            seed=seed,
                            capture=num,
                            threshold=threshold,
                            protocol=proto,
                            n=int(mask.sum()),
                            changes=int(
                                (
                                    (p[mask] >= threshold) != (noisy[mask] >= threshold)
                                ).sum()
                            ),
                        )
                        if np.unique(y[mask]).size == 2:
                            a, b = [
                                metrics(y[mask], v[mask], threshold) for v in (p, noisy)
                            ]
                            row.update(
                                ba_loss=a["ba"] - b["ba"],
                                recall_loss=a["recall"] - b["recall"],
                                fpr_increase=b["fpr"] - a["fpr"],
                            )
                        noise.append(row)
            # Two capture clusters give only four possible ordered bootstrap samples.
            for threshold in sorted(set(freeze["cuts"].values()) | {0.5}):
                for metric in ["ba_loss", "recall_loss", "fpr_increase"]:
                    a, b = [
                        r[metric]
                        for r in noise
                        if r["seed"] == seed
                        and r["threshold"] == threshold
                        and r["protocol"] == "all"
                    ]
                    bootstrap.append(
                        dict(
                            seed=seed,
                            threshold=threshold,
                            metric=metric,
                            lower=min(a, b),
                            upper=max(a, b),
                            mean=(a + b) / 2,
                            clusters=2,
                        )
                    )
            rng = np.random.default_rng(seed)
            sample = pd.concat(
                [d.sample(250, random_state=seed) for d in frames[6:]],
                ignore_index=True,
            )
            x = view(sample)
            raw = tree.predict_proba(x)[:, 1]
            p = predict(x)
            pred = p >= cut
            correct = pred == sample.label.to_numpy()
            tree_shap = shap.TreeExplainer(
                tree, feature_perturbation="tree_path_dependent"
            )
            tree_shap.shap_values(x[:1])
            phi, full, peak = explain(tree_shap, x)
            trigger = np.abs(p - cut) <= trigger_cut
            selected_time = None
            fidelity = None
            if trigger.any():
                start = time.perf_counter()
                local = batch_cached(tree_shap, x[trigger])
                selected_time = time.perf_counter() - start
                fidelity = float(np.max(abs(local - phi[trigger])))
                np.testing.assert_allclose(local, phi[trigger], rtol=0, atol=1e-10)
            rmse = float(
                np.sqrt(np.mean((phi.sum(1) + tree_shap.expected_value[1] - raw) ** 2))
            )
            shuffled = clone(tree).fit(
                view(train), rng.permutation(train.label.to_numpy())
            )
            rnd = shap.TreeExplainer(
                shuffled, feature_perturbation="tree_path_dependent"
            )
            other = batch_cached(rnd, x)
            denom = np.linalg.norm(phi, axis=1) * np.linalg.norm(other, axis=1)
            cos = np.divide(
                (phi * other).sum(1),
                denom,
                out=np.full(len(phi), np.nan),
                where=denom > 0,
            )
            idx = np.argsort(-abs(phi), axis=1, kind="stable")[:, :3]
            masked = x.copy()
            masked[np.arange(len(x))[:, None], idx] = view(train).mean(0)[idx]
            deltas = compute_deletion_metrics(p, predict(masked), pred)
            sep = separation_estimate(deltas["fidelity_signed"], correct)
            explain_rows.append(
                dict(
                    seed=seed,
                    n=len(x),
                    incorrect=int((~correct).sum()),
                    rmse=rmse,
                    randomization_cosine=np.nanmean(cos),
                    defined_cosines=int(np.isfinite(cos).sum()),
                    signed_separation=sep["separation"],
                    separation_status=sep["status"],
                    triggered=int(trigger.sum()),
                    full_seconds=full,
                    peak_python_bytes=peak,
                    selective_seconds=selected_time,
                    max_difference=fidelity,
                    saving_fraction=1 - selected_time / full if selected_time else None,
                )
            )
            pd.DataFrame(
                dict(
                    capture=sample.part + 9,
                    flow_id=sample.flow_id,
                    label=sample.label,
                    probability=p,
                    correct=correct,
                    triggered=trigger,
                    randomization_cosine=cos,
                    **deltas,
                )
            ).to_parquet(OUT / f"unsw_shap_{seed}.parquet", index=False)
            print("Replayed seed", seed, flush=True)
    for name, rows in [
        ("noise", noise),
        ("noise_intervals", bootstrap),
        ("shap", explain_rows),
    ]:
        pd.DataFrame(rows).to_csv(OUT / f"unsw_{name}.csv", index=False)


if __name__ == "__main__":
    run()
