"""Gap 5 mixed-class cohorts + normalized class-conditional fidelity runner.

Preserves original C0 attack-only 500-pair cohort and evaluates C1 mixed
250 Benign + 250 Attack cohort across all 18 frozen bundles (E1-E6 x seeds 11/22/42).
Saves outputs under results/hybrid_gaps/gap5/.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.remaining_replay import iter_all_18_bundles, valid_rows
from src.explainability.cohort_builder import sample_mixed_cohort
from src.explainability.conditional_separation import class_conditional_separation, separation_estimate
from src.explainability.normalized_fidelity import compute_deletion_metrics
from src.explainability.reliability import model_randomisation_cosine, numerical_additivity, topk

OUT = ROOT / "results" / "hybrid_gaps" / "gap5"
FEATURE_COLS = [
    "flow_duration_s",
    "fwd_packets",
    "bwd_packets",
    "total_packets",
    "packet_rate",
    "fwd_bwd_pkt_ratio",
]


def _phi_values(expl, X: np.ndarray) -> np.ndarray:
    sv = expl.shap_values(X, check_additivity=False)
    if isinstance(sv, list):
        return np.asarray(sv[1], dtype=np.float64)
    if sv.ndim == 3:
        return np.asarray(sv[:, :, 1], dtype=np.float64)
    return np.asarray(sv, dtype=np.float64)


def main() -> None:
    parser = argparse.ArgumentParser(description="Gap 5 Mixed-Class Fidelity & Separation")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 42])
    parser.add_argument("--cohort-size", type=int, default=500)
    args = parser.parse_args()
    if not args.all:
        parser.print_help()
        return

    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)

    c0_orig_p = ROOT / "results/root_cause_fix/gap5/gap5_500_reliability.csv"
    if c0_orig_p.exists():
        pd.read_csv(c0_orig_p).to_csv(OUT / "original_h5_gate.csv", index=False)

    manifest_rows = []
    add_rows = []
    rand_rows = []
    sep_cls_rows = []
    ablation_rows = []
    ext_rows = []

    for exp, src, tgt, seed, bundle, test in iter_all_18_bundles():
        if seed not in args.seeds:
            continue
        system = bundle["system"]
        rf = system.clf
        rng = np.random.default_rng(seed + 700)

        valid_mask = valid_rows(system, test.raw[FEATURE_COLS])
        valid_idx = np.flatnonzero(valid_mask)
        idx_rel, cmeta = sample_mixed_cohort(test.y[valid_idx], n_total=args.cohort_size, seed=seed)
        c1_ids = valid_idx[idx_rel]

        raw_c1 = test.raw.iloc[c1_ids][FEATURE_COLS].reset_index(drop=True)
        y_c1 = test.y[c1_ids]
        X_c1 = np.asarray(system.pre.transform(raw_c1), dtype=np.float64)
        bg_mean = np.asarray(bundle["s_train"].X, dtype=np.float64).mean(axis=0)

        random_rf = copy.deepcopy(rf)
        for est in random_rf.estimators_:
            tr = est.tree_
            leaves = np.flatnonzero(tr.children_left == -1)
            tr.value[leaves] = tr.value[rng.permutation(leaves)]

        expl = shap.TreeExplainer(rf, feature_perturbation="tree_path_dependent")
        expl_rand = shap.TreeExplainer(random_rf, feature_perturbation="tree_path_dependent")

        phi = _phi_values(expl, X_c1)
        phi_rand = _phi_values(expl_rand, X_c1)

        ev = np.asarray(expl.expected_value, dtype=np.float64)
        base = float(ev[1] if ev.size > 1 else ev.reshape(-1)[0])
        p_c1 = rf.predict_proba(X_c1)[:, 1]
        cal_p = system.cal.predict(p_c1) if system.cal is not None else p_c1
        y_pred = (cal_p >= system.cfg.threshold).astype(int)
        correct = y_pred == y_c1

        # Top-3 SHAP deletion vs matched random-3 deletion control
        cols_topk = topk(phi, 3)
        X_mask_topk = X_c1.copy()
        X_mask_topk[np.arange(len(X_c1))[:, None], cols_topk] = bg_mean[cols_topk]
        p_mask_topk = rf.predict_proba(X_mask_topk)[:, 1]

        cols_rand = np.array([rng.choice(X_c1.shape[1], 3, replace=False) for _ in range(len(X_c1))])
        X_mask_rand = X_c1.copy()
        X_mask_rand[np.arange(len(X_c1))[:, None], cols_rand] = bg_mean[cols_rand]
        p_mask_rand = rf.predict_proba(X_mask_rand)[:, 1]

        del_topk = compute_deletion_metrics(p_c1, p_mask_topk, y_pred)
        del_rand = compute_deletion_metrics(p_c1, p_mask_rand, y_pred)

        add_st = numerical_additivity(p_c1, np.full(len(p_c1), base), phi)
        rand_st = model_randomisation_cosine(phi, phi_rand)

        sep_x1 = separation_estimate(del_topk["fidelity_orig"], correct, min_support=20)
        sep_x3 = separation_estimate(del_topk["fidelity_norm"], correct, min_support=20)
        sep_x6 = separation_estimate(del_rand["fidelity_orig"], correct, min_support=20)

        cls_orig = class_conditional_separation(del_topk["fidelity_orig"], correct, y_pred, min_support=20)
        cls_norm = class_conditional_separation(del_topk["fidelity_norm"], correct, y_pred, min_support=20)

        manifest_rows.append({"experiment": exp, "seed": seed, "source": src, "target": tgt, **cmeta})
        add_rows.append({"experiment": exp, "seed": seed, **add_st})
        rand_rows.append({"experiment": exp, "seed": seed, **rand_st})

        for r in cls_orig:
            sep_cls_rows.append({"experiment": exp, "seed": seed, "metric": "original", **r})
        for r in cls_norm:
            sep_cls_rows.append({"experiment": exp, "seed": seed, "metric": "normalized", **r})

        for ab_id, cohort, metric, st in [
            ("X1", "Mixed", "Original", sep_x1),
            ("X3", "Mixed", "Normalized", sep_x3),
            ("X6", "Mixed", "Random_Control", sep_x6),
        ]:
            ablation_rows.append(
                {
                    "ablation_id": ab_id,
                    "cohort": cohort,
                    "metric": metric,
                    "experiment": exp,
                    "seed": seed,
                    **st,
                }
            )

        ext_rows.append(
            {
                "experiment": exp,
                "seed": seed,
                "n_benign": cmeta["n_benign"],
                "n_attack": cmeta["n_attack"],
                "x1_mixed_orig_sep": sep_x1["separation"],
                "x1_status": sep_x1["status"],
                "x3_mixed_norm_sep": sep_x3["separation"],
                "x3_status": sep_x3["status"],
                "x6_rand_ctrl_sep": sep_x6["separation"],
                "additivity_rmse": add_st["additivity_rmse"],
                "rand_cosine": rand_st["model_randomisation_cosine"],
            }
        )
        print(f"[gap5-mixed] {exp} s{seed}: X1_sep={sep_x1['separation']:.4f} ({sep_x1['status']}), X3_norm_sep={sep_x3['separation']:.4f} ({sep_x3['status']}), rmse={add_st['additivity_rmse']:.2e}", flush=True)

    pd.DataFrame(manifest_rows).to_csv(OUT / "cohort_manifest.csv", index=False)
    pd.DataFrame(add_rows).to_csv(OUT / "additivity.csv", index=False)
    pd.DataFrame(rand_rows).to_csv(OUT / "randomization.csv", index=False)
    pd.DataFrame(sep_cls_rows).to_csv(OUT / "separation_by_class.csv", index=False)
    pd.DataFrame(ablation_rows).to_csv(OUT / "ablation.csv", index=False)
    ext_df = pd.DataFrame(ext_rows)
    ext_df.to_csv(OUT / "extension_results.csv", index=False)
    (OUT / "manifest.json").write_text(
        json.dumps({"runs": len(ext_df), "elapsed_s": round(time.perf_counter() - t0, 2), "cohort_size": args.cohort_size}, indent=2),
        encoding="utf-8",
    )
    print(f"Done in {time.perf_counter() - t0:.1f}s | X1 defined={(ext_df['x1_status']=='defined').sum()}/{len(ext_df)}, X1>=0.05={(ext_df['x1_mixed_orig_sep']>=0.05).sum()}/{len(ext_df)}, X3>=0.05={(ext_df['x3_mixed_norm_sep']>=0.05).sum()}/{len(ext_df)}")


if __name__ == "__main__":
    main()
