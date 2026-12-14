"""Phase 2. Evaluate locked policies and separate retrospective matched rankings."""
import json
from pathlib import Path

from evidence import (identity, models, np, outcomes, pd, replay_target, run_name, save, sha)
from freeze import directory, frozen_inputs
from selective import (DIRECTIONS, LEVELS, METHODS, bootstrap, curve, fixed_mask, gate,
                       group_ids, holm, metrics, paired_effect, rankings, require)


def choose(d, policy, ids):
    orders = rankings(d["R"], d["p"], d["hard_invalid"], ids, policy["target"], policy["seed"])
    masks = {"rf_full": np.ones(len(ids), dtype=bool)}
    for c in LEVELS:
        cuts = policy["cutoffs"][str(c)]
        for method, key in (("original", "original_tau"), ("group", "tau")):
            masks[f"{method}_{c}"] = gate(d["R"], d["hard_invalid"], cuts[key])
        for method, order in orders.items():
            masks[f"{method}_{c}"] = fixed_mask(order, len(ids), c)
    return orders, masks


def paired_counts(y, pred, masks, inverse):
    # All methods see identical groups in identical order. The draw is shared across seeds.
    return np.stack([np.stack([
        np.stack([paired_effect(y, pred, masks[f"{method}_{c}"], metric, inverse)
                  for method in METHODS], axis=1)
        for metric in ("selective_risk", "fpr_accepted")], axis=1) for c in LEVELS], axis=1)


def assess(m, policy, freeze_hash, tables, exports):
    name = run_name(m)
    d, frame = replay_target(m, policy)
    ids = np.arange(len(frame), dtype=np.int64)
    groups = group_ids(frame)
    unique, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    orders, masks = choose(d, policy, ids)
    y, target_sha = outcomes(m, frame, d, masks, policy)
    pred = d["label"]
    meta = dict(**identity(m), target_cohort_sha256=target_sha, freeze_sha256=freeze_hash)
    exports[f"acceptance_masks/{name}.npz"] = dict(**meta, target_row_index=ids, group_id=groups,
        actual_label=y, predicted_label=pred, **{k: d[k] for k in ("U", "D", "V", "R", "p", "hard_invalid")},
        **masks, **{"order_"+k: v for k, v in orders.items()})
    print(name, "verified original masks and cohort", target_sha[:12], flush=True)
    # Uniform random sampling without replacement has the eligible pool's expected error
    # and expected benign FPR (conditional on at least one accepted benign example).
    eligible = np.zeros(len(ids), bool)
    eligible[orders["qacs"]] = True
    expected = metrics(y, pred, eligible)
    tables["cohorts"].append(dict(**meta, target_rows=len(ids), distinct_groups=len(unique),
        largest_group=int(counts.max()), eligible_rows=int(eligible.sum()),
        hard_invalid=int(d["hard_invalid"].sum()), nonfinite_risk=int((~np.isfinite(d["R"])).sum()),
        expected_random_risk=expected["selective_risk"], expected_random_fpr=expected["fpr_accepted"],
        V_nonzero_eligible=int((d["V"][eligible] != 0).sum()), previously_evaluated=True,
        independent_h3_eligible=False))
    areas = {}
    for method, order in orders.items():
        values, areas[method] = curve(pred != y, order)
        grid = np.unique(np.r_[np.linspace(1, len(order), 201, dtype=int),
                               [len(ids)*c//100 for c in LEVELS]])
        for k in grid:
            tables["curves"].append(dict(experiment=m["experiment"], seed=m["seed"], method=method,
                n_accepted=k, coverage=k/len(ids), selective_risk=values[k-1]))
    group_sizes = counts[inverse]
    bins = {"1": group_sizes == 1, "2-9": (group_sizes >= 2) & (group_sizes < 10),
            "10-99": (group_sizes >= 10) & (group_sizes < 100),
            "100-999": (group_sizes >= 100) & (group_sizes < 1000), "1000+": group_sizes >= 1000}
    exact = dict(group_id=unique, rows=counts, attacks=np.bincount(inverse, weights=y).astype(int),
                 columns=np.array(["tn", "fp", "fn", "tp"]))
    for mask_id, accept in masks.items():
        method, percent = mask_id.split("_")
        c = int(percent) if percent != "full" else 100
        mode = "diagnostic" if method in METHODS else ("reference" if method == "rf" else "source_cutoff")
        key = dict(experiment=m["experiment"], seed=m["seed"], mask_id=mask_id, mode=mode,
                   target_coverage=c/100, method=method)
        data = metrics(y, pred, accept)
        require(method == "rf" or not np.any(accept & ~eligible), "Ineligible flow accepted")
        tables["confusion"].append(dict(**key, **data))
        for label, where in bins.items():
            if where.any():
                tables["groups"].append(dict(**key, group_size=label,
                    n_groups=len(np.unique(groups[where])), **metrics(y[where], pred[where], accept[where])))
        code = 4 * inverse[accept] + 2*y[accept] + pred[accept]
        exact[mask_id] = np.bincount(code, minlength=4*len(unique)).reshape(-1, 4).astype(np.int32)
        if mode == "diagnostic":
            tables["matched"].append({**meta, **key, **data, **areas[method],
                "coverage_ceiling": eligible.mean(), "exact_floor_count": data["n_accepted"] == len(y)*c//100})
        if method == "group":
            original = metrics(y, pred, masks["original_"+str(c)])
            weights = dict(zip(("weight_u", "weight_d", "weight_v"), policy["engine"]["weights"]))
            tables["deployment"].append({**meta, **key, **weights, **policy["cutoffs"][str(c)],
                **data, **{"original_"+k: v for k, v in original.items()},
                "in_70_90_band": .70 <= data["coverage"] <= .90,
                "exact_floor_count": data["n_accepted"] == len(y)*c//100})
    exports[f"diagnostics/{name}_target_group_counts.npz"] = exact
    return target_sha, paired_counts(y, pred, masks, inverse)


def evaluate(out):
    frozen_inputs(out)
    lock_hash = sha(out/"manifests/freeze.json")
    require(not (out/"fixed_coverage_results.csv").exists(), "Evaluation already exported")
    runs = models()
    tables = {k: [] for k in ("cohorts", "curves", "confusion", "groups", "matched", "deployment")}
    exports, tests = {}, []
    for exp in DIRECTIONS:
        matrices, hashes = {}, set()
        for m in runs:
            if m["experiment"] != exp:
                continue
            policy = json.loads((out/f"calibration/{run_name(m)}.json").read_text(encoding="utf-8"))
            digest, matrices[m["seed"]] = assess(m, policy, lock_hash, tables, exports)
            hashes.add(digest)
        require(len(hashes) == 1, "Pairing across different cohorts is forbidden")
        print("Paired group bootstrap", exp, flush=True)
        tests.extend(bootstrap(exp, matrices))
        del matrices
    require(len(tests) == 24, "Incomplete Holm family")
    for row, adjusted in zip(tests, holm([r["p_raw"] for r in tests])):
        row.update(p_adj_holm=adjusted, holm_family=24, alpha=0.05)
    matched = pd.DataFrame(tables["matched"])
    primary = matched[matched.method == "qacs"]
    require(len(matched) == 54 and len(primary) == 18 and matched.exact_floor_count.all(), "Coverage grid")
    held = pd.read_csv(out/"calibration/source_final_validation.csv")
    deployment = pd.DataFrame(tables["deployment"]).merge(
        held.rename(columns={"original_coverage": "original_holdout_coverage",
                             "group_calibrated_coverage": "holdout_coverage"}),
        on=["experiment", "seed", "target_coverage", "run_id"], validate="one_to_one")
    require(len(deployment) == 18, "Source cutoff grid")
    exports.update({"fixed_coverage_results.csv": primary, "calibration_results.csv": deployment,
                    "fixed_coverage/matched_baselines.csv": matched,
                    "diagnostics/confusion_matrices.csv": tables["confusion"],
                    "diagnostics/group_performance.csv": tables["groups"],
                    "diagnostics/target_cohorts.csv": tables["cohorts"],
                    "figures/risk_coverage_curves.csv": tables["curves"], "h3_statistical_results.csv": tests})
    frozen_inputs(out)
    require(sha(out/"manifests/freeze.json") == lock_hash, "Lock changed during evaluation")
    for relative, data in exports.items():
        save(out/relative, data)
    save(out/"manifests/evaluation.json", dict(freeze_sha256=lock_hash,
         implementation_sha256=sha(Path(__file__)), files={p: sha(out/p) for p in exports},
         fresh_cohorts=0, h3_independent="pending", original_h3="unchanged"))
    print("All 18 QACS configurations and 36 matched controls exported.")


if __name__ == "__main__":
    evaluate(directory())
