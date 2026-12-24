"""Post hoc checks on frozen Friday development scores. No target model selection."""
import json
import time
import tracemalloc
import numpy as np
import pandas as pd
import shap
from scripts.v9_development import partitions, scores, view, metrics, OUT
from src.defense.pareto_optimizer import exact_pareto_search
from src.defense.selective_policies import (
    class_conditional_accept,
    evaluate_selective_mask,
)
from src.defense.joint_risk.feasibility_certificate import (
    compute_feasibility_certificate,
)


def explain(explainer, x):
    tracemalloc.start()
    start = time.perf_counter()
    values = np.vstack(
        [
            explainer.shap_values(x[i : i + 128], check_additivity=False)[:, :, 1]
            for i in range(0, len(x), 128)
        ]
    )
    elapsed = time.perf_counter() - start
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return values, elapsed, peak


def run():
    days = partitions()
    train = pd.concat(days[:3], ignore_index=True)
    cal, test = days[3:]
    y = test.label.to_numpy()
    rows = []
    policies = []
    noise = []
    for seed in [11, 22, 42]:
        frozen = pd.read_parquet(OUT / f"friday_{seed}.parquet")
        t = frozen.threshold.iloc[0]
        model, pc, _ = scores(train, cal, seed, "multiview")
        x = view(test)
        p = model.predict_proba(x)[:, 1]
        np.testing.assert_allclose(p, frozen.p, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(frozen.flow_id, test.flow_id)
        # Source-calibrated class-specific uncertainty thresholds
        for cov, cap in [(0.8, 0.1), (0.95, 0.15)]:
            yc = cal.label.to_numpy()
            oracle = compute_feasibility_certificate(yc, pc >= t, cov, cap)
            row = dict(
                seed=seed, target=cov, cap=cap, source_oracle=oracle["oracle_feasible"]
            )
            policies.append(row)
            if not oracle["oracle_feasible"]:
                continue
            par = exact_pareto_search(
                -abs(pc - t), yc, pc >= t, np.ones(len(pc), bool), cov, cap
            )
            row.update(
                source_feasible=par["feasible"], tau0=par["tau_0"], tau1=par["tau_1"]
            )
            if par["feasible"]:
                mask = class_conditional_accept(
                    -abs(p - t), p >= t, par["tau_0"], par["tau_1"]
                )
                row.update(
                    evaluate_selective_mask(y, p >= t, mask),
                    base_recall=float((p[y == 1] >= t).mean()),
                )
        rng = np.random.default_rng(seed)
        pert = test.copy()
        # One clock factor per flow preserves zeros, time ordering and directional ratios.
        factor = rng.uniform(0.99, 1.01, len(test))
        for col in test:
            if col.endswith("_ms") and col != "first_seen_ms":
                pert[col] = test[col] * factor
        pn = model.predict_proba(view(pert))[:, 1]
        for proto in [None, *sorted(test.protocol.unique())]:
            mask = (
                np.ones(len(test), bool)
                if proto is None
                else test.protocol.to_numpy() == proto
            )
            b = mask & (y == 0)
            a = mask & (y == 1)
            rec = float((p[a] >= t).mean() - (pn[a] >= t).mean()) if a.any() else None
            fpr = float((pn[b] >= t).mean() - (p[b] >= t).mean()) if b.any() else None
            noise.append(
                dict(
                    seed=seed,
                    protocol="all" if proto is None else proto,
                    n=int(mask.sum()),
                    recall_loss=rec,
                    fpr_increase=fpr,
                    ba_loss=(rec + fpr) / 2 if a.any() and b.any() else None,
                )
            )
        idx = rng.choice(len(x), 500, replace=False)
        batch = x[idx]
        trigger = np.abs(p[idx] - t) <= np.quantile(abs(pc - t), 0.30)
        tree = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
        tree.shap_values(batch[:1])
        full, cost, peak = explain(tree, batch)
        if trigger.any():
            selected, partial, part_peak = explain(tree, batch[trigger])
            np.testing.assert_allclose(selected, full[trigger], atol=1e-10)
        else:
            partial = part_peak = 0
        base = tree.expected_value[1]
        rmse = np.sqrt(np.mean((full.sum(1) + base - p[idx]) ** 2))
        orig = p[idx] >= t
        correct = orig == y[idx]
        deleted = batch.copy()
        top = np.argmax(abs(full), axis=1)
        deleted[np.arange(len(idx)), top] = np.median(view(train), axis=0)[top]
        delta = (p[idx] - model.predict_proba(deleted)[:, 1]) * np.where(orig, 1, -1)
        row = dict(
            seed=seed,
            n=len(idx),
            triggered=int(trigger.sum()),
            full_s=cost,
            selected_s=partial,
            full_python_peak=peak,
            partial_python_peak=part_peak,
            savings=1 - partial / cost,
            rmse=rmse,
            incorrect=int((~correct).sum()),
            signed_separation=delta[correct].mean() - delta[~correct].mean()
            if correct.any() and not correct.all()
            else None,
        )
        for size in [16, 64]:
            bg = view(train.sample(size, random_state=seed))
            other = shap.TreeExplainer(
                model, data=bg, feature_perturbation="interventional"
            )
            vals = other.shap_values(batch[:32], check_additivity=False)[:, :, 1]
            row["interventional_rmse_" + str(size)] = np.sqrt(
                np.mean((vals.sum(1) + other.expected_value[1] - p[idx[:32]]) ** 2)
            )
            row["top_agreement_" + str(size)] = (
                np.argmax(abs(vals), axis=1) == top[:32]
            ).mean()
        rows.append(row)
    for name, table in [
        ("policy", policies),
        ("clock_noise", noise),
        ("tree_checks", rows),
    ]:
        pd.DataFrame(table).to_csv(OUT / (name + ".csv"), index=False)


if __name__ == "__main__":
    run()
