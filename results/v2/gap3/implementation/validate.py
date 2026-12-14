"""Cross-check serialized results against original model evidence, ranks, and count identities."""
import json

from evidence import BASE, group_ids, inventory, models, np, paths, pd, run_name, sha
from freeze import directory, frozen_inputs
from selective import LEVELS, METHODS, metrics, rankings, require


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-11, equal_nan=True)


def check_rates(row, y, pred, accept):
    truth, guesses = y[accept], pred[accept]
    k, n = len(truth), len(y)
    tp = int(np.count_nonzero((truth == 1) & (guesses == 1)))
    tn = int(np.count_nonzero((truth == 0) & (guesses == 0)))
    fp = int(np.count_nonzero((truth == 0) & (guesses == 1)))
    fn = int(np.count_nonzero((truth == 1) & (guesses == 0)))
    require(tp+tn+fp+fn == k and k > 0 and 0 < truth.sum() < k, "Invalid class composition")
    pos = tp/(tp + (fp+fn)/2)
    neg = tn/(tn + (fp+fn)/2)
    close([row.n_accepted, row.n_total, row.n_inspect, row.coverage, row.inspection_rate,
           row.tn, row.fp, row.fn, row.tp, row.selective_risk, row.fpr_accepted,
           row.attack_recall_accepted, row.macro_f1],
          [k, n, n-k, k/n, 1-k/n, tn, fp, fn, tp, (truth != guesses).mean(),
           guesses[truth == 0].mean(), guesses[truth == 1].mean(), (pos+neg)/2])


def independent_areas(errors):
    # An error at position i contributes 1/k to each prefix k at least i.
    n = len(errors)
    harmonic = np.cumsum((1/np.arange(n, 0, -1)))[::-1]
    actual = harmonic[errors].sum()/n
    best = harmonic[n-int(errors.sum()):].sum()/n
    return [actual, best, actual-best]


def check_stats(matched, stats):
    require(len(stats) == 24 and (stats.independent_cohorts == 0).all(), "H3 cohort scope")
    p = stats.p_raw.to_numpy()
    for row in stats.itertuples():
        subset = matched[(matched.experiment == row.experiment) &
                         (matched.target_coverage == row.target_coverage)]
        pairs = subset.pivot(index="seed", columns="method", values=row.metric)
        close(row.qacs_minus_baseline, (pairs.qacs - pairs[row.baseline]).mean())
        # Independent Holm check via rank counts, including ties.
        adjusted = min(1., max(x*np.sum(p >= x) for x in p if x <= row.p_raw))
        close(row.p_adj_holm, adjusted)
        require(row.ci95_low <= row.ci95_high and 0 < row.p_raw <= 1, "Bootstrap result")


def validate(out):
    lock = frozen_inputs(out)
    evaluation = json.loads((out/"manifests/evaluation.json").read_text(encoding="utf-8"))
    require(evaluation["freeze_sha256"] == sha(out/"manifests/freeze.json"), "Freeze digest")
    require(evaluation["implementation_sha256"] == sha(BASE/"implementation/evaluate.py"), "Evaluation code")
    for path, expected in evaluation["files"].items():
        require(sha(out/path) == expected, "Changed evaluation " + path)
    read = lambda path: pd.read_csv(out/path)
    fixed = read("fixed_coverage_results.csv")
    matched = read("fixed_coverage/matched_baselines.csv")
    deploy = read("calibration_results.csv")
    matrices = read("diagnostics/confusion_matrices.csv")
    summary = read("group_selection_audit.csv")
    stats = read("h3_statistical_results.csv")
    require(len(fixed) == len(deploy) == 18 and len(matched) == 54 and len(matrices) == 96, "Grid")
    pd.testing.assert_frame_equal(fixed, matched[matched.method == "qacs"].reset_index(drop=True))
    check_stats(matched, stats)
    overlaps, sensitivity = [], []
    for m in models():
        name = run_name(m)
        exp, seed = m["experiment"], m["seed"]
        select = lambda t: t[(t.experiment == exp) & (t.seed == seed)]
        cuts = json.loads((out/f"calibration/{name}.json").read_text(encoding="utf-8"))
        with np.load(out/f"acceptance_masks/{name}.npz", allow_pickle=False) as data:
            a = {k: data[k] for k in data.files}
        require(str(a["model_hash"]) == m["model_hash"] and str(a["run_id"]) == m["run_id"]
                and str(a["freeze_sha256"]) == evaluation["freeze_sha256"], "Mask identity")
        f = paths(m)
        with np.load(f["evaluation_inputs"], allow_pickle=False) as raw:
            gs = group_ids(pd.DataFrame(raw["source"]))
            gt = group_ids(pd.DataFrame(raw["target"]))
            np.testing.assert_array_equal(gt, a["group_id"])
            np.testing.assert_array_equal(raw["target_labels"], a["actual_label"])
        profile = read(f"diagnostics/{name}_source_groups.csv")
        valid = profile[profile.eligible]
        close(valid.mass_after.values, np.repeat(1/len(valid), len(valid)))
        close(valid.mass_before.values, valid.rows.values/valid.rows.sum())
        audit = select(summary).iloc[0]
        close([audit.selection_rows, audit.attack_rows, audit.selection_groups],
              [profile.rows.sum(), profile.attacks.sum(), len(profile)])
        # Overlap in feature values is possible across different datasets even for unrelated flows.
        exclusive = ~np.isin(gt, gs)
        overlap = dict(experiment=exp, seed=seed, source=m["source"], target=m["target"],
                       shared_feature_vectors=len(np.intersect1d(gs, gt)), target_rows=len(gt),
                       shared_target_rows=int((~exclusive).sum()), disjoint_target_rows=int(exclusive.sum()))
        role_sets = []
        for role in ("train", "calibration", "selection", "final_validation"):
            group_set = set(gs[np.load(f["partition_"+role], allow_pickle=False)])
            require(all(not group_set.intersection(prev) for prev in role_sets), "Source group reuse")
            role_sets.append(group_set)
            overlap["shared_with_"+role] = len(group_set.intersection(set(gt)))
        require(not np.isin(gt[exclusive], gs).any(), "Shared feature in disjoint sensitivity")
        overlaps.append(overlap)
        y, pred = a["actual_label"], a["predicted_label"]
        risk, hard, ids = a["R"], a["hard_invalid"], a["target_row_index"]
        np.testing.assert_array_equal(ids, np.arange(len(y)))
        np.testing.assert_array_equal(pred, (a["p"] >= cuts["engine"]["threshold"]).astype(int))
        u, d, v = cuts["engine"]["weights"]
        np.testing.assert_array_equal(risk, u*a["U"] + d*a["D"] + v*a["V"])
        reverse = rankings(risk[::-1], a["p"][::-1], hard[::-1], ids[::-1], m["target"], seed)
        areas = {}
        for method in METHODS:
            order = a["order_"+method]
            np.testing.assert_array_equal(order, ids[::-1][reverse[method]])
            require(len(np.unique(order)) == len(order), "Duplicate position")
            areas[method] = independent_areas((y != pred)[order])
        with np.load(out/f"diagnostics/{name}_target_group_counts.npz", allow_pickle=False) as by_group:
            np.testing.assert_array_equal(by_group["group_id"], np.unique(gt))
            for row in select(matrices).itertuples():
                mask = a[row.mask_id]
                check_rates(row, y, pred, mask)
                close(by_group[row.mask_id].sum(axis=0), [row.tn, row.fp, row.fn, row.tp])
                if row.method != "rf":
                    require(not (mask & (hard | ~np.isfinite(risk))).any(), "Invalid flow")
                if row.method in METHODS:
                    sub = a["order_"+row.method]
                    sub = sub[exclusive[sub]]
                    new_mask = np.zeros(len(gt), bool)
                    new_mask[sub[:int(exclusive.sum())*round(100*row.target_coverage)//100]] = True
                else:
                    new_mask = mask
                sensitivity.append(dict(experiment=exp, seed=seed, method=row.method, mask_id=row.mask_id,
                    target_coverage=row.target_coverage, mode=row.mode, excluded=overlap["shared_target_rows"],
                    **metrics(y[exclusive], pred[exclusive], new_mask[exclusive])))
        with np.load(f["acceptance_masks"], allow_pickle=False) as old:
            for c in LEVELS:
                cut = cuts["cutoffs"][str(c)]
                ordered = np.sort(valid.risk.to_numpy(dtype=risk.dtype))
                require(float(ordered[(len(ordered)*c-1)//100]) == cut["tau"], "Rebuilt cutoff mismatch")
                np.testing.assert_array_equal(a[f"original_{c}"], old["qacs_three_signal_"+str(c/100)])
                np.testing.assert_array_equal(a[f"group_{c}"], (~hard) & np.isfinite(risk) & (risk <= cut["tau"]))
        for row in select(deploy).itertuples():
            check_rates(row, y, pred, a[row.mask_id])
        for row in select(matched).itertuples():
            mask = a[row.mask_id]
            k = len(gt)*round(100*row.target_coverage)//100
            require(mask.sum() == k, "Count mismatch")
            np.testing.assert_array_equal(np.sort(a["order_"+row.method][:k]), np.flatnonzero(mask))
            check_rates(row, y, pred, mask)
            close([row.aurc, row.oracle_aurc, row.e_aurc], areas[row.method])
        print("Checked", name, flush=True)
    before = json.loads((out/"manifests/protected_before.json").read_text(encoding="utf-8"))
    require(before == inventory(), "Protected files changed")
    proof = dict(protected_files=len(before), models_and_results=sum(k.startswith(("models/", "results/"))
                 for k in before), verified_inputs=len(read("manifests/verified_inputs.csv")),
                 verified_coverage_points=len(fixed), checked_masks=len(matrices),
                 recomputed_rankings=len(matched)//3, checked_contrasts=len(stats),
                 protected_snapshot_sha256=lock["files"]["manifests/protected_before.json"],
                 files_changed=0, original_masks_reproduced=18, independent_h3_completed=False)
    print(proof, flush=True)
    return proof, overlaps, sensitivity


if __name__ == "__main__":
    validate(directory())
