"""Paired inference on run-level evidence. Missing comparisons remain explicit."""

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare

from src.evaluation.cohort_evidence import check_shap_lineage, identity_errors
from src.evaluation.statistical_tests import decide, holm, paired_test
from src.explainability.shap_conditions import MIN_PAIRS

KEYS = ["experiment", "seed", "run_id", "model_hash", "feature_mapping_hash"]
EXPERIMENTS = ("E1", "E2", "E3", "E4", "E5", "E6")
EXPECTED = {(e, s) for e in EXPERIMENTS for s in (11, 22, 42)}


def missing(reason):
    return {"outcome": "inconclusive", "evidence": reason}


def _complete(frame):
    return (set(KEYS + ["data_mode"]) <= set(frame)
            and not frame[KEYS].isna().any().any() and frame.data_mode.eq("real").all()
            and set(zip(frame.experiment, frame.seed)) == EXPECTED
            and len(frame[KEYS].drop_duplicates()) == len(EXPECTED)
            and frame.feature_mapping_hash.nunique() == 1)


def _contrast(records, hypothesis, name, left, right, metric, *, coverage=False):
    paired = left[KEYS + [metric]].merge(
        right[KEYS + [metric] + (["coverage"] if coverage else [])],
        on=KEYS, how="inner", suffixes=("_left", "_right"), validate="one_to_one")
    if coverage:
        paired = paired[paired.coverage.between(0.7, 0.9)]
    test = paired_test(paired[metric + "_left"], paired[metric + "_right"])
    records.append({"id": hypothesis, "comparison": name, "metric": metric, **test})


def _summarize(records, policy):
    if not records:
        return {}
    for row, adjusted in zip(records, holm([row["p_value"] for row in records])):
        row["p_adj_holm"] = adjusted
        effect = row["mean_diff"] != 0 if row["id"] == "H1" else row["mean_diff"] > 0
        row["outcome"] = decide(adjusted, policy[row["id"]]["alpha"], effect)
    results = {}
    for name, frame in pd.DataFrame(records).groupby("id"):
        all_valid = frame.p_value.notna().all()
        passed = frame.outcome.eq("supported")
        # H5 asks whether any reliability measure degrades after correction.
        success = passed.any() if name == "H5" else passed.all()
        status = "supported" if success and all_valid else (
            "not supported" if all_valid else "inconclusive (insufficient pairs)")
        detail = (f"{int(passed.sum())}/{len(frame)} contrasts supported, "
                  f"{int(frame.n_pairs.min())}–{int(frame.n_pairs.max())} matched runs")
        if name == "H3":
            detail += ", restricted to achieved coverage 70–90%"
        if name == "H2":
            detail += ", source-calibrated coverage points"
        if len(frame) == 1:
            detail = f"mean difference={frame.mean_diff.iloc[0]:.6f}, n={frame.n_pairs.iloc[0]}"
        out = {"outcome": status, "evidence": detail}
        if len(frame) == 1:
            out.update(p_value=frame.p_value.iloc[0], p_adj_holm=frame.p_adj_holm.iloc[0])
        results[name] = out
    return results


def evaluate_classification(main, ablations, selective, policy):
    records = []
    results = {k: missing("Missing matched real runs") for k in ("H1", "H2", "H3")}
    cross = main[main.experiment.isin(EXPERIMENTS)].copy()
    within = main[main.experiment.isin([f"WITHIN_{e}" for e in EXPERIMENTS])].copy()
    within["experiment"] = within.experiment.str.removeprefix("WITHIN_")
    if not _complete(cross) or len(cross) != len(EXPECTED):
        return results, records
    if (_complete(within) and len(within) == len(EXPECTED) and "partition" in within
            and within.partition.eq("source_final_validation").all()
            and within.source.eq(within.target).all()
            and cross.set_index(KEYS).source.sort_index().equals(within.set_index(KEYS).source.sort_index())):
        _contrast(records, "H1", "cross minus within", cross, within, "macro_f1")
    for group, data in (("H2", ablations), ("H3", selective)):
        if data is None or not _complete(data):
            continue
        if not data[KEYS].drop_duplicates().set_index(KEYS).index.sort_values().equals(
                cross.set_index(KEYS).index.sort_values()):
            continue
        if group == "H2":
            for cov in policy[group]["coverages"]:
                at = data[data["mode"].eq("source_calibrated_coverage") & data.target_coverage.eq(cov)]
                for arm in ("A1_U_only", "A2_D_only", "A3_V_only"):
                    _contrast(records, group, f"{arm} minus A7 at {cov}", at[at.ablation == arm],
                              at[at.ablation == "A7_U_D_V"], "selective_risk")
        else:
            for cov in (0.7, 0.8, 0.9):
                qacs = data[data.method.eq("qacs_three_signal") & data.target_coverage.eq(cov)]
                for metric in ("selective_risk", "fpr_accepted"):
                    _contrast(records, group, f"RF minus QACS at {cov}",
                              data[data.method == "rf_no_abstention"], qacs, metric, coverage=True)
    results.update(_summarize(records, policy))
    # Report the nominal operating points separately. No target labels or
    # realized target quantiles enter threshold selection.
    if any(row["id"] == "H3" for row in records):
        sensitivity = []
        for cov in (0.7, 0.8, 0.9):
            gated = selective[selective.method.eq("qacs_three_signal") & selective.target_coverage.eq(cov)]
            for metric in ("selective_risk", "fpr_accepted"):
                _contrast(sensitivity, "H3", f"RF minus QACS at source target {cov}",
                          selective[selective.method == "rf_no_abstention"], gated, metric)
        _summarize(sensitivity, policy)
        for row in sensitivity:
            row["id"] = "H3_exploratory"
        records.extend(sensitivity)
    return results, records


def evaluate_h5(summary, pairs, policy):
    if summary is None or pairs is None or not _complete(summary):
        return missing("Missing matched real SHAP runs"), []
    try:
        check_shap_lineage(summary, pairs)
    except (ValueError, KeyError) as exc:
        return missing(f"Invalid SHAP evidence: {exc}"), []
    valid = summary[summary.condition_status.eq("complete") & summary.n_matched_pairs.ge(MIN_PAIRS)]
    clean = valid[valid.condition == "clean_source"]
    comparison = valid[valid.condition == "valid_adversarial"]
    if not _complete(clean) or not _complete(comparison):
        return missing("Need clean and valid-adversarial measurements for each of six runs"), []
    if not pairs.loc[pairs.condition == "valid_adversarial", "validity_status"].eq("valid").all():
        return missing("Unverified comparison pairs"), []
    records = []
    for metric in ("fidelity_gap", "stability_cosine", "stability_overlap",
                   "stability_spearman", "consistency_cosine"):
        _contrast(records, "H5", "clean minus valid-adversarial", clean, comparison, metric)
    return _summarize(records, policy)["H5"], records


def evaluate_h4(summary, flows, policy):
    """Offline paired comparison across budget levels in complete observational logs."""
    if summary is None or flows is None or not _complete(summary) or not _complete(flows):
        return missing("No complete matched real robustness release"), []
    if "modified_features" not in flows or identity_errors(flows):
        return missing("Feature identities are missing or inconsistent"), []
    records = []
    budgets = policy["H4"]["budgets"]
    if len(summary) != 216 or len(flows) != 43200:
        return missing("Incomplete robustness grid"), []
    keys = KEYS + ["attack_type", "budget"]
    counts = flows.groupby(keys).size().sort_index()
    if (not counts.eq(200).all() or not counts.index.equals(summary.set_index(keys).index.sort_values())
            or flows.duplicated(keys + ["target_row_index"]).any()):
        return missing("Cohorts or denominators disagree"), []
    for kind in ("transfer", "score", "label"):
        at = summary[summary.attack_type == kind]
        values = at.pivot(index=KEYS, columns="budget", values="evasion_rate_valid").reindex(columns=budgets)
        if values.shape != (len(EXPECTED), len(budgets)) or not np.isfinite(values.to_numpy()).all():
            return missing("Incomplete paired observations"), []
        p = 1.0 if values.nunique(axis=1).eq(1).all() else float(friedmanchisquare(*values.to_numpy().T).pvalue)
        records.append({"id": "H4", "comparison": kind, "metric": "evasion_rate_valid",
                        "n_pairs": len(values), "p_value": p, "test": "Friedman"})
    for row, p in zip(records, holm([x["p_value"] for x in records])):
        row.update(p_adj_holm=p, outcome=decide(p))
    invalid = flows[flows.modified_is_valid.eq(False)]
    if invalid.empty:
        return missing("Budget contrasts recorded, no invalid-flow capture evidence"), records
    passed = all(row["outcome"] == "supported" for row in records) and invalid.flagged_inspect.eq(True).all()
    return {"outcome": "supported" if passed else "not supported",
            "evidence": f"Three corrected Friedman tests, {len(invalid)} invalid observations"}, records
