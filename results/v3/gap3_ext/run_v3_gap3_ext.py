"""Step 2 — Gap 3 V3 Extension: 6-Direction Coverage Control + Separate E3 Base-Model Study."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"
os.environ["JOBLIB_MULTIPROCESSING"] = "0"

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "results/v3"))
sys.path.insert(0, str(ROOT / "results/v3/gap3"))

from common_v3_loader import (  # noqa: E402
    FEATURES_6,
    holm_adjust,
    iter_all_18_bundles,
    snapshot_protected_files,
)
from run_v3_pipeline import (  # noqa: E402
    GroupClassRiskCalibrator,
    deterministic_rank_mask,
    eval_signals,
    evaluate_acceptance_metrics,
    group_hashes,
    source_threshold_at_level,
    stable_tie_keys,
)
from scripts.run_gap_evidence import select_source_threshold  # noqa: E402
from src.defense.constraints import ConstraintValidator  # noqa: E402
from src.defense.domain_score import KNNDomainScore  # noqa: E402
from src.defense.risk_fusion import calibrate_weights_and_tau  # noqa: E402
from src.defense.uncertainty import uncertainty  # noqa: E402
from src.models.calibration import ProbCalibrator  # noqa: E402
from src.qacs import QACSConfig, QACSIDS  # noqa: E402

OUT_DIR = ROOT / "results/v3/gap3_ext"
LEVELS = (70, 80, 90)


def run_all() -> None:
    for sub in ("tables", "acceptance_masks", "manifests"):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)
    protected_before = snapshot_protected_files()

    # Part A: Extend Protocols A, B, C to E2, E4, E5, E6
    new_rows = []
    e3_retrain_rows = []

    for exp, src_name, tgt_name, seed, bundle, test in iter_all_18_bundles():
        if exp in ("E2", "E4", "E5", "E6"):
            t0 = time.perf_counter()
            system = bundle["system"]
            src_sel_df = bundle["s_val"].raw
            ys_sel = bundle["s_val"].y
            tgt_df = test.raw
            yt = test.y

            sel_sig = eval_signals(system, src_sel_df)
            tgt_sig = eval_signals(system, tgt_df)

            sel_groups = group_hashes(src_sel_df)
            tgt_groups = group_hashes(tgt_df)

            sel_elig = (~sel_sig["hard_invalid"].astype(bool)) & np.isfinite(sel_sig["risk"])
            tgt_elig = (~tgt_sig["hard_invalid"].astype(bool)) & np.isfinite(tgt_sig["risk"])

            orig_w = tuple(float(x) for x in system.cfg.weights)
            cal = GroupClassRiskCalibrator(orig_w)
            cal.fit(
                sel_sig["uncertainty"], sel_sig["domain_score"], sel_sig["constraint_score"],
                sel_sig["y_pred"], ys_sel, sel_elig, sel_groups,
            )
            sel_scores = cal.score_all(sel_sig["uncertainty"], sel_sig["domain_score"], sel_sig["constraint_score"], sel_sig["y_pred"], sel_elig)
            tgt_scores = cal.score_all(tgt_sig["uncertainty"], tgt_sig["domain_score"], tgt_sig["constraint_score"], tgt_sig["y_pred"], tgt_elig)

            row_ids = np.arange(len(yt), dtype=np.int64)
            tie_keys = stable_tie_keys(row_ids, tgt_name, f"tie_s{seed}")
            rand_keys = stable_tie_keys(row_ids, tgt_name, f"random_s{seed}").astype(np.float64)
            conf_scores = 1.0 - np.maximum(tgt_sig["p_attack"], 1.0 - tgt_sig["p_attack"])
            masks_to_save = {"target_row_index": row_ids, "target_group_hash": tgt_groups}

            for level in LEVELS:
                tau_or = source_threshold_at_level(sel_scores["qacs_original"], sel_elig, sel_groups, level, False)
                tau_og = source_threshold_at_level(sel_scores["qacs_original"], sel_elig, sel_groups, level, True)
                tau_lg = source_threshold_at_level(sel_scores["logistic_group"], sel_elig, sel_groups, level, True)

                for mname, mask in (
                    ("qacs_original_row", tgt_elig & (tgt_scores["qacs_original"] <= tau_or)),
                    ("qacs_original_group", tgt_elig & (tgt_scores["qacs_original"] <= tau_og)),
                    ("logistic_group", tgt_elig & (tgt_scores["logistic_group"] <= tau_lg)),
                ):
                    metrics = evaluate_acceptance_metrics(mask, yt, tgt_sig["y_pred"], tgt_groups, tgt_elig)
                    new_rows.append({"protocol": "A_frozen_source", "experiment": exp, "seed": seed, "level": level, "method": mname, **metrics})
                    masks_to_save[f"A_{mname}_{level}"] = mask

                for mname, sc in (
                    ("qacs_original", tgt_scores["qacs_original"]),
                    ("logistic_group", tgt_scores["logistic_group"]),
                    ("confidence", conf_scores),
                    ("random", rand_keys),
                ):
                    mask, _ = deterministic_rank_mask(sc, tgt_elig, tie_keys, level)
                    metrics = evaluate_acceptance_metrics(mask, yt, tgt_sig["y_pred"], tgt_groups, tgt_elig)
                    new_rows.append({"protocol": "B_fixed_ranking", "experiment": exp, "seed": seed, "level": level, "method": mname, **metrics})
                    masks_to_save[f"B_{mname}_{level}"] = mask

                for mname, sc in (
                    ("qacs_original", tgt_scores["qacs_original"]),
                    ("logistic_group", tgt_scores["logistic_group"]),
                    ("confidence", conf_scores),
                ):
                    tau_u = float(np.quantile(sc[tgt_elig], level / 100.0))
                    mask = tgt_elig & (sc <= tau_u)
                    metrics = evaluate_acceptance_metrics(mask, yt, tgt_sig["y_pred"], tgt_groups, tgt_elig)
                    new_rows.append({"protocol": "C_unlabeled_target_quantile", "experiment": exp, "seed": seed, "level": level, "method": mname, **metrics})
                    masks_to_save[f"C_{mname}_{level}"] = mask

            np.savez_compressed(OUT_DIR / "acceptance_masks" / f"{exp}_s{seed}.npz", **masks_to_save)
            print(f"Gap 3 Ext {exp} seed={seed} done in {time.perf_counter()-t0:.1f}s", flush=True)

        # Part B: Separate E3 Base-Model Retraining Study (HistGradientBoosting + balanced sample weights on source only)
        if exp == "E3":
            t1 = time.perf_counter()
            system = bundle["system"]
            s_train, s_cal, s_sel = bundle["s_train"], bundle["s_cal"], bundle["s_val"]
            sw = np.where(s_train.y == 1, 0.5 / max(s_train.y.mean(), 1e-6), 0.5 / max(1.0 - s_train.y.mean(), 1e-6))
            hgb = HistGradientBoostingClassifier(max_iter=150, max_depth=8, learning_rate=0.08, random_state=seed)
            hgb.fit(s_train.X, s_train.y, sample_weight=sw)
            p_cal = ProbCalibrator(method="isotonic").fit(hgb.predict_proba(s_cal.X)[:, 1], s_cal.y, s_cal)
            p_sel = p_cal.predict(hgb.predict_proba(s_sel.X)[:, 1])
            thr = float(select_source_threshold(s_sel.y, p_sel, max_fpr=0.05, objective="attack_recall"))

            dom = KNNDomainScore(k=5, max_ref=50000, seed=seed).fit(s_train, s_sel)
            val = ConstraintValidator(str(ROOT / "configs/constraints.yaml"))
            U_s = uncertainty(p_sel)
            D_s = dom.score(s_sel.X)
            V_s, h_s = val.score(s_sel.raw)
            rfit = calibrate_weights_and_tau(U_s, D_s, V_s, (p_sel >= thr) == s_sel.y, h_s, target_coverage=0.8, step=0.1, s_val=s_sel)
            hgb_sys = QACSIDS(system.pre, hgb, p_cal, uncertainty, dom, val, QACSConfig(weights=tuple(rfit["weights"]), tau=float(rfit["tau"]), tau_e=float(rfit["tau"]), threshold=thr))

            dec_t = hgb_sys.decide(test.raw)
            tgt_groups = group_hashes(test.raw)
            tgt_elig = (~dec_t["hard_invalid"].astype(bool)) & np.isfinite(dec_t["R"])
            tie_keys = stable_tie_keys(np.arange(len(test.y)), "cic", f"hgb_s{seed}")
            for mname, sc in (
                ("hgb_qacs_80", dec_t["R"]),
                ("hgb_full_100", np.zeros(len(test.y))),
            ):
                if mname == "hgb_full_100":
                    mask = np.ones(len(test.y), dtype=bool)
                else:
                    mask, _ = deterministic_rank_mask(sc, tgt_elig, tie_keys, 80)
                metrics = evaluate_acceptance_metrics(mask, test.y, dec_t["label"], tgt_groups, tgt_elig)
                e3_retrain_rows.append({"model": "E3_HGB_balanced", "seed": seed, "method": mname, "threshold": thr, **metrics})
            print(f"Gap 3 Ext E3-HGB seed={seed} done in {time.perf_counter()-t1:.1f}s", flush=True)

    # Combine E1/E3 from results/v3/gap3 with E2/E4/E5/E6
    e1_e3 = pd.read_csv(ROOT / "results/v3/gap3/phase3/coverage_control_results.csv")
    all_cov = pd.concat([e1_e3, pd.DataFrame(new_rows)], ignore_index=True)
    all_cov.to_csv(OUT_DIR / "tables/coverage_6dir.csv", index=False)
    pd.DataFrame(e3_retrain_rows).to_csv(OUT_DIR / "tables/retrained_e3_selective.csv", index=False)

    # 6-direction H3 Wilcoxon test at matched coverage (Protocol B & Protocol C)
    h3_rows = []
    for proto in ("B_fixed_ranking", "C_unlabeled_target_quantile"):
        for level in LEVELS:
            sub = all_cov[(all_cov["protocol"] == proto) & (all_cov["level"] == level)]
            for cand in ("qacs_original", "logistic_group"):
                bases = ("random", "confidence") if proto == "B_fixed_ranking" else ("confidence",)
                for base in bases:
                    for ep in ("selective_risk", "fpr_accepted"):
                        dir_m = sub.groupby(["experiment", "method"])[ep].mean().unstack("method")
                        run_m = sub.pivot(index=["experiment", "seed"], columns="method", values=ep)
                        diff_d = (dir_m[cand] - dir_m[base]).dropna()
                        w_d, p_d = stats.wilcoxon(diff_d, alternative="less") if (diff_d != 0).any() else (0.0, 1.0)
                        h3_rows.append({
                            "level_type": "direction_means_6pairs", "protocol": proto, "coverage": level,
                            "candidate": cand, "baseline": base, "endpoint": ep, "n": int(len(diff_d)),
                            "mean_diff_pp": float(diff_d.mean() * 100.0), "p_raw": float(p_d),
                        })
                        diff_r = (run_m[cand] - run_m[base]).dropna()
                        w_r, p_r = stats.wilcoxon(diff_r, alternative="less") if (diff_r != 0).any() else (0.0, 1.0)
                        h3_rows.append({
                            "level_type": "run_level_18runs", "protocol": proto, "coverage": level,
                            "candidate": cand, "baseline": base, "endpoint": ep, "n": int(len(diff_r)),
                            "mean_diff_pp": float(diff_r.mean() * 100.0), "p_raw": float(p_r),
                        })

    h3_df = pd.DataFrame(h3_rows)
    h3_df["p_holm"] = holm_adjust(h3_df["p_raw"].to_numpy())
    h3_df["significant_0_05"] = h3_df["p_holm"] < 0.05
    h3_df.to_csv(OUT_DIR / "tables/h3_6dir_results.csv", index=False)

    protected_after = snapshot_protected_files()
    assert protected_before == protected_after, "Protected files modified!"
    (OUT_DIR / "manifests/protected_files_verification.json").write_text(
        json.dumps({"protected_file_count": len(protected_after), "all_unchanged": True}, indent=2),
        encoding="utf-8",
    )
    print("Gap 3 V3 Ext (18 runs + E3-HGB) complete!", flush=True)


if __name__ == "__main__":
    run_all()
