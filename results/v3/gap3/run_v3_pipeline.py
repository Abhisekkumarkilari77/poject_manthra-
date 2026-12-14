"""Gap 3 V3 — Phases 2-6 Scientific Validation Pipeline.

Preserves all existing models, checkpoints, source files, and V1/V2 results.
Writes exclusively under results/v3/gap3/. Never uses target labels for
calibration, threshold selection, or model selection.
"""

import hashlib
import json
import os
import sys
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"
os.environ["JOBLIB_MULTIPROCESSING"] = "0"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.defense.constraints import ConstraintValidator  # noqa: E402
from src.defense.uncertainty import uncertainty  # noqa: E402
from src.evaluation.replay import load_bundle, sealed_runs  # noqa: E402
from src.utils.leakage import DataSplit  # noqa: E402

V3_DIR = ROOT / "results/v3/gap3"
LEVELS = (70, 80, 90)
SEEDS = (11, 22, 42)
DIRECTIONS = ("E1", "E3")
RNG_N_BOOT = 999


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_protected_files() -> dict:
    """Hash all protected directories (excluding results/v3 and __pycache__)."""
    protected = {}
    for top in ("src", "scripts", "configs", "docs", "models", "tests"):
        base = ROOT / top
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                protected[p.relative_to(ROOT).as_posix()] = {
                    "size": p.stat().st_size,
                    "sha256": sha256_file(p),
                }
    return protected


def eval_signals(system, raw_df: pd.DataFrame) -> dict:
    dec = system.decide(raw_df)
    return {
        "p_attack": dec["p"],
        "uncertainty": dec["U"],
        "domain_score": dec["D"],
        "constraint_score": dec["V"],
        "risk": dec["R"],
        "hard_invalid": dec["hard_invalid"],
        "y_pred": dec["label"],
    }


def group_hashes(df: pd.DataFrame) -> np.ndarray:
    rounded = df.astype(np.float64).round(6)
    return pd.util.hash_pandas_object(rounded, index=False).to_numpy(dtype=np.uint64)


def stable_tie_keys(ids: np.ndarray, dataset: str, namespace: str) -> np.ndarray:
    salt = f"QACS-IDS/gap3/v3/{namespace}/{dataset}/".encode("ascii")
    return np.fromiter(
        (int.from_bytes(hashlib.sha256(salt + str(int(i)).encode("ascii")).digest()[:8], "big") for i in ids),
        dtype=np.uint64,
        count=len(ids),
    )


def group_inverse_weights(groups: np.ndarray) -> np.ndarray:
    """Equal total weight per distinct 6-feature group."""
    _, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
    w = 1.0 / counts[inv].astype(np.float64)
    return w / w.mean()


def compute_aurc_eaurc(risk_scores: np.ndarray, errors: np.ndarray, eligible_mask: np.ndarray) -> tuple[float, float]:
    """AURC and Excess-AURC over the eligible pool."""
    idx = np.flatnonzero(eligible_mask)
    if len(idx) == 0:
        return float("nan"), float("nan")
    order = idx[np.argsort(risk_scores[idx], kind="mergesort")]
    sorted_err = errors[order].astype(np.float64)
    cum_err = np.cumsum(sorted_err) / np.arange(1, len(sorted_err) + 1)
    aurc = float(cum_err.mean())
    oracle_err = np.sort(sorted_err)
    oracle_aurc = float((np.cumsum(oracle_err) / np.arange(1, len(oracle_err) + 1)).mean())
    return aurc, aurc - oracle_aurc


def source_threshold_at_level(scores: np.ndarray, eligible_mask: np.ndarray, groups: np.ndarray, level: int, group_balanced: bool) -> float:
    ok = eligible_mask & np.isfinite(scores)
    if not ok.any():
        raise ValueError("No eligible rows for threshold selection")
    if not group_balanced:
        return float(np.quantile(scores[ok], level / 100.0))
    _, first = np.unique(groups[ok], return_index=True)
    distinct = np.sort(scores[ok][first])
    pos = max(0, (len(distinct) * level - 1) // 100)
    return float(distinct[pos])


def deterministic_rank_mask(scores: np.ndarray, eligible_mask: np.ndarray, tie_keys: np.ndarray, level: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic prefix mask accepting floor(N * level / 100) rows from eligible pool."""
    n_total = len(scores)
    k = (n_total * level) // 100
    pool = np.flatnonzero(eligible_mask & np.isfinite(scores))
    if len(pool) < k:
        raise ValueError(f"Eligible pool {len(pool)} < requested {k}")
    order = pool[np.lexsort((np.arange(n_total)[pool], tie_keys[pool], scores[pool]))]
    mask = np.zeros(n_total, dtype=bool)
    mask[order[:k]] = True
    return mask, order


def evaluate_acceptance_metrics(
    mask: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
    eligible_mask: np.ndarray,
) -> dict:
    n_total = len(y_true)
    n_acc = int(mask.sum())
    n_ins = n_total - n_acc
    coverage = n_acc / n_total

    y_acc = y_true[mask]
    p_acc = y_pred[mask]
    err_acc = (y_acc != p_acc)

    selective_risk = float(err_acc.mean()) if n_acc > 0 else float("nan")

    benign_acc = (y_acc == 0)
    atk_acc = (y_acc == 1)
    fp_acc = int(((y_acc == 0) & (p_acc == 1)).sum())
    tp_acc = int(((y_acc == 1) & (p_acc == 1)).sum())
    fn_acc = int(((y_acc == 1) & (p_acc == 0)).sum())

    fpr_accepted = float(fp_acc / benign_acc.sum()) if benign_acc.sum() > 0 else float("nan")
    accepted_attack_recall = float(tp_acc / atk_acc.sum()) if atk_acc.sum() > 0 else float("nan")
    attack_selective_risk = float(1.0 - accepted_attack_recall) if np.isfinite(accepted_attack_recall) else float("nan")

    total_attacks = int((y_true == 1).sum())
    overall_auto_attack_recall = float(tp_acc / total_attacks) if total_attacks > 0 else float("nan")
    attack_escape_rate = float(fn_acc / total_attacks) if total_attacks > 0 else float("nan")
    inspected_attacks = int(((~mask) & (y_true == 1)).sum())
    attack_inspection_rate = float(inspected_attacks / total_attacks) if total_attacks > 0 else float("nan")

    # Worst-group accepted risk among groups with >=10 accepted rows
    worst_group_risk = float("nan")
    if n_acc > 0:
        acc_df = pd.DataFrame({"g": groups[mask], "err": err_acc.astype(np.float64)})
        grp_stats = acc_df.groupby("g")["err"].agg(["count", "mean"])
        big = grp_stats[grp_stats["count"] >= 10]
        if len(big) > 0:
            worst_group_risk = float(big["mean"].max())

    return {
        "n_total": n_total,
        "n_accepted": n_acc,
        "n_inspect": n_ins,
        "coverage": float(coverage),
        "selective_risk": selective_risk,
        "fpr_accepted": fpr_accepted,
        "attack_selective_risk": attack_selective_risk,
        "accepted_attack_recall": accepted_attack_recall,
        "overall_auto_attack_recall": overall_auto_attack_recall,
        "attack_inspection_rate": attack_inspection_rate,
        "attack_escape_rate": attack_escape_rate,
        "worst_group_risk": worst_group_risk,
        "tp_accepted": tp_acc,
        "fp_accepted": fp_acc,
        "fn_accepted": fn_acc,
        "inspected_attacks": inspected_attacks,
        "total_attacks": total_attacks,
    }


class GroupClassRiskCalibrator:
    """Fits group-balanced logistic and class-conditional isotonic risk calibrators on source_selection."""

    def __init__(self, orig_weights: tuple[float, float, float]):
        self.orig_weights = orig_weights
        self.logistic = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
        self.iso_by_pred = {}
        self.class_offset = {0: 0.0, 1: 0.0}

    def fit(self, u: np.ndarray, d: np.ndarray, v: np.ndarray, y_pred: np.ndarray, y_true: np.ndarray, eligible_mask: np.ndarray, groups: np.ndarray):
        ok = eligible_mask & np.isfinite(u) & np.isfinite(d) & np.isfinite(v)
        X = np.column_stack([u[ok], d[ok], v[ok]])
        err = (y_pred[ok] != y_true[ok]).astype(int)
        w = group_inverse_weights(groups[ok])

        # 1. Group-balanced logistic regression
        self.logistic.fit(X, err, sample_weight=w)
        log_scores = self.logistic.predict_proba(X)[:, 1]

        # 2. Class-conditional isotonic calibration on logistic risk scores
        pred_ok = y_pred[ok]
        for cls in (0, 1):
            cls_mask = (pred_ok == cls)
            if cls_mask.sum() >= 20 and len(np.unique(err[cls_mask])) > 1:
                iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
                iso.fit(log_scores[cls_mask], err[cls_mask], sample_weight=w[cls_mask])
                self.iso_by_pred[cls] = iso
            else:
                self.iso_by_pred[cls] = None

    def score_all(self, u: np.ndarray, d: np.ndarray, v: np.ndarray, y_pred: np.ndarray, eligible_mask: np.ndarray) -> dict[str, np.ndarray]:
        n = len(u)
        wu, wd, wv = self.orig_weights
        orig = wu * u + wd * d + wv * v

        ok = eligible_mask & np.isfinite(u) & np.isfinite(d) & np.isfinite(v)
        log_out = np.full(n, np.nan, dtype=np.float64)
        iso_out = np.full(n, np.nan, dtype=np.float64)
        if ok.any():
            X = np.column_stack([u[ok], d[ok], v[ok]])
            log_p = self.logistic.predict_proba(X)[:, 1]
            log_out[ok] = log_p
            iso_p = log_p.copy()
            pred_ok = y_pred[ok]
            for cls in (0, 1):
                iso = self.iso_by_pred.get(cls)
                if iso is not None:
                    cm = (pred_ok == cls)
                    if cm.any():
                        iso_p[cm] = iso.predict(log_p[cm])
            iso_out[ok] = iso_p

        return {
            "qacs_original": orig,
            "logistic_group": log_out,
            "isotonic_group_class": iso_out,
        }


def run_all():
    V3_DIR.mkdir(parents=True, exist_ok=True)
    for sub in ("phase2", "phase3", "phase4", "phase5", "phase6", "acceptance_masks", "figures", "manifests"):
        (V3_DIR / sub).mkdir(parents=True, exist_ok=True)

    protected_before = snapshot_protected_files()
    runs = sealed_runs(ROOT)

    phase2_rows = []
    frozen_calibrators = {}
    phase3_rows = []
    phase4_root_rows = []
    group_confusion_rows = []
    aurc_rows = []

    # Store target data per (direction, seed) for Phase 5 group-clustered bootstrap
    target_store = {"E1": [], "E3": []}

    for exp in DIRECTIONS:
        for seed in SEEDS:
            m = runs[(exp, seed)]
            bundle, test = load_bundle(m, ROOT)
            system = bundle["system"]
            src_sel_df = bundle["s_val"].raw
            src_fval_df = bundle["s_fval"].raw
            ys_sel = bundle["s_val"].y
            ys_fval = bundle["s_fval"].y
            tgt_df = test.raw
            yt = test.y

            sel_sig = eval_signals(system, src_sel_df)
            fval_sig = eval_signals(system, src_fval_df)
            tgt_sig = eval_signals(system, tgt_df)

            sel_groups = group_hashes(src_sel_df)
            fval_groups = group_hashes(src_fval_df)
            tgt_groups = group_hashes(tgt_df)

            sel_elig = (~sel_sig["hard_invalid"].astype(bool)) & np.isfinite(sel_sig["risk"])
            fval_elig = (~fval_sig["hard_invalid"].astype(bool)) & np.isfinite(fval_sig["risk"])
            tgt_elig = (~tgt_sig["hard_invalid"].astype(bool)) & np.isfinite(tgt_sig["risk"])

            # Phase 2: Fit group-balanced + class-conditional calibrators on source_selection ONLY
            orig_w = tuple(float(x) for x in system.cfg.weights)
            cal = GroupClassRiskCalibrator(orig_w)
            cal.fit(
                sel_sig["uncertainty"], sel_sig["domain_score"], sel_sig["constraint_score"],
                sel_sig["y_pred"], ys_sel, sel_elig, sel_groups,
            )

            sel_scores = cal.score_all(sel_sig["uncertainty"], sel_sig["domain_score"], sel_sig["constraint_score"], sel_sig["y_pred"], sel_elig)
            fval_scores = cal.score_all(fval_sig["uncertainty"], fval_sig["domain_score"], fval_sig["constraint_score"], fval_sig["y_pred"], fval_elig)
            tgt_scores = cal.score_all(tgt_sig["uncertainty"], tgt_sig["domain_score"], tgt_sig["constraint_score"], tgt_sig["y_pred"], tgt_elig)

            # Evaluate Phase 2 on source_fval
            fval_err = (fval_sig["y_pred"] != ys_fval).astype(np.float64)
            fval_w = group_inverse_weights(fval_groups)
            for method_name, sc in fval_scores.items():
                aurc, eaurc = compute_aurc_eaurc(sc, fval_err, fval_elig)
                sc_ok = np.clip(sc[fval_elig], 0.0, 1.0)
                brier = float(brier_score_loss(fval_err[fval_elig], sc_ok, sample_weight=fval_w[fval_elig]))
                phase2_rows.append({
                    "experiment": exp,
                    "seed": seed,
                    "method": method_name,
                    "source_fval_aurc": aurc,
                    "source_fval_eaurc": eaurc,
                    "source_fval_group_brier": brier,
                    "logistic_coef_u": float(cal.logistic.coef_[0][0]),
                    "logistic_coef_d": float(cal.logistic.coef_[0][1]),
                    "logistic_coef_v": float(cal.logistic.coef_[0][2]),
                })

            # Freeze source-calibrated thresholds for all levels
            frozen_taus = {}
            for level in LEVELS:
                frozen_taus[f"original_row_{level}"] = source_threshold_at_level(sel_scores["qacs_original"], sel_elig, sel_groups, level, group_balanced=False)
                frozen_taus[f"original_group_{level}"] = source_threshold_at_level(sel_scores["qacs_original"], sel_elig, sel_groups, level, group_balanced=True)
                frozen_taus[f"logistic_group_{level}"] = source_threshold_at_level(sel_scores["logistic_group"], sel_elig, sel_groups, level, group_balanced=True)
                frozen_taus[f"isotonic_group_class_{level}"] = source_threshold_at_level(sel_scores["isotonic_group_class"], sel_elig, sel_groups, level, group_balanced=True)

            frozen_calibrators[f"{exp}_s{seed}"] = {
                "logistic_intercept": float(cal.logistic.intercept_[0]),
                "logistic_coefs": [float(x) for x in cal.logistic.coef_[0]],
                "frozen_source_taus": frozen_taus,
            }

            # Phase 3: Evaluate all 3 coverage-control protocols on target
            n_tgt = len(yt)
            row_ids = np.arange(n_tgt, dtype=np.int64)
            tie_keys = stable_tie_keys(row_ids, m["target"], f"tie_s{seed}")
            rand_keys = stable_tie_keys(row_ids, m["target"], f"random_s{seed}").astype(np.float64)
            conf_scores = 1.0 - np.maximum(tgt_sig["p_attack"], 1.0 - tgt_sig["p_attack"])

            tgt_err = (tgt_sig["y_pred"] != yt).astype(np.float64)

            # Target AURC & E-AURC
            for mname, sc in {**tgt_scores, "confidence": conf_scores, "random": rand_keys}.items():
                aurc, eaurc = compute_aurc_eaurc(sc, tgt_err, tgt_elig)
                aurc_rows.append({"experiment": exp, "seed": seed, "method": mname, "target_aurc": aurc, "target_eaurc": eaurc})

            masks_to_save = {"target_row_index": row_ids, "target_group_hash": tgt_groups}

            for level in LEVELS:
                # Protocol A: Frozen source-calibrated thresholds
                proto_a = {
                    "qacs_original_row": tgt_elig & (tgt_scores["qacs_original"] <= frozen_taus[f"original_row_{level}"]),
                    "qacs_original_group": tgt_elig & (tgt_scores["qacs_original"] <= frozen_taus[f"original_group_{level}"]),
                    "logistic_group": tgt_elig & (tgt_scores["logistic_group"] <= frozen_taus[f"logistic_group_{level}"]),
                    "isotonic_group_class": tgt_elig & (tgt_scores["isotonic_group_class"] <= frozen_taus[f"isotonic_group_class_{level}"]),
                }
                for mname, mask in proto_a.items():
                    metrics = evaluate_acceptance_metrics(mask, yt, tgt_sig["y_pred"], tgt_groups, tgt_elig)
                    phase3_rows.append({"protocol": "A_frozen_source", "experiment": exp, "seed": seed, "level": level, "method": mname, **metrics})
                    masks_to_save[f"A_{mname}_{level}"] = mask

                # Protocol B: Deterministic retrospective fixed-coverage ranking
                proto_b_scores = {
                    "qacs_original": tgt_scores["qacs_original"],
                    "logistic_group": tgt_scores["logistic_group"],
                    "isotonic_group_class": tgt_scores["isotonic_group_class"],
                    "confidence": conf_scores,
                    "random": rand_keys,
                }
                for mname, sc in proto_b_scores.items():
                    mask, _ = deterministic_rank_mask(sc, tgt_elig, tie_keys, level)
                    metrics = evaluate_acceptance_metrics(mask, yt, tgt_sig["y_pred"], tgt_groups, tgt_elig)
                    phase3_rows.append({"protocol": "B_fixed_ranking", "experiment": exp, "seed": seed, "level": level, "method": mname, **metrics})
                    masks_to_save[f"B_{mname}_{level}"] = mask

                # Protocol C: Unlabeled target-adaptive quantile calibration (strictly no target labels!)
                for mname in ("qacs_original", "logistic_group", "isotonic_group_class", "confidence"):
                    sc = proto_b_scores[mname]
                    tau_u = float(np.quantile(sc[tgt_elig], level / 100.0))
                    mask = tgt_elig & (sc <= tau_u)
                    metrics = evaluate_acceptance_metrics(mask, yt, tgt_sig["y_pred"], tgt_groups, tgt_elig)
                    phase3_rows.append({"protocol": "C_unlabeled_target_quantile", "experiment": exp, "seed": seed, "level": level, "method": mname, **metrics})
                    masks_to_save[f"C_{mname}_{level}"] = mask

            np.savez_compressed(V3_DIR / "acceptance_masks" / f"{exp}_s{seed}.npz", **masks_to_save)

            # Save target arrays for Phase 5
            target_store[exp].append({
                "seed": seed,
                "y_true": yt,
                "y_pred": tgt_sig["y_pred"],
                "groups": tgt_groups,
                "masks": masks_to_save,
            })

            # Phase 4: Root-cause diagnostics for full target cohort
            p_raw = system.clf.predict_proba(system.pre.transform(tgt_df))[:, 1]
            p_cal = tgt_sig["p_attack"]
            thr = float(system.cfg.threshold)
            phase4_root_rows.append({
                "experiment": exp,
                "seed": seed,
                "decision_threshold": thr,
                "source_attack_rate": float(np.mean(bundle["s_train"].y)),
                "target_attack_rate": float(yt.mean()),
                "rf_raw_p_attack_mean_on_attacks": float(p_raw[yt == 1].mean()),
                "rf_raw_p_attack_mean_on_benign": float(p_raw[yt == 0].mean()),
                "cal_p_attack_mean_on_attacks": float(p_cal[yt == 1].mean()),
                "cal_p_attack_mean_on_benign": float(p_cal[yt == 0].mean()),
                "pct_attacks_above_threshold": float((p_cal[yt == 1] >= thr).mean()),
                "pct_attacks_above_0_5": float((p_cal[yt == 1] >= 0.5).mean()),
                "mean_risk_on_attacks": float(tgt_scores["qacs_original"][yt == 1].mean()),
                "mean_risk_on_benign": float(tgt_scores["qacs_original"][yt == 0].mean()),
                "mean_risk_on_tp": float(tgt_scores["qacs_original"][(yt == 1) & (tgt_sig["y_pred"] == 1)].mean()) if ((yt == 1) & (tgt_sig["y_pred"] == 1)).any() else float("nan"),
                "mean_risk_on_fn": float(tgt_scores["qacs_original"][(yt == 1) & (tgt_sig["y_pred"] == 0)].mean()),
            })

            # Group-wise confusion summary for Protocol B qacs_original vs logistic_group at 80%
            for mname in ("qacs_original", "logistic_group", "isotonic_group_class"):
                mask80 = masks_to_save[f"B_{mname}_80"]
                gdf = pd.DataFrame({
                    "group_hash": tgt_groups[mask80],
                    "tn": ((yt[mask80] == 0) & (tgt_sig["y_pred"][mask80] == 0)).astype(int),
                    "fp": ((yt[mask80] == 0) & (tgt_sig["y_pred"][mask80] == 1)).astype(int),
                    "fn": ((yt[mask80] == 1) & (tgt_sig["y_pred"][mask80] == 0)).astype(int),
                    "tp": ((yt[mask80] == 1) & (tgt_sig["y_pred"][mask80] == 1)).astype(int),
                })
                gsum = gdf.groupby("group_hash").sum()
                gsum["n"] = gsum[["tn", "fp", "fn", "tp"]].sum(axis=1)
                gsum["err_rate"] = (gsum["fp"] + gsum["fn"]) / gsum["n"]
                group_confusion_rows.append({
                    "experiment": exp,
                    "seed": seed,
                    "method": mname,
                    "level": 80,
                    "n_groups_accepted": int(len(gsum)),
                    "groups_with_error_gt_50pct": int((gsum["err_rate"] > 0.5).sum()),
                    "largest_group_size": int(gsum["n"].max()),
                    "worst_group_err_ge10": float(gsum.loc[gsum["n"] >= 10, "err_rate"].max()) if (gsum["n"] >= 10).any() else float("nan"),
                })

    # Write Phase 2, 3, 4 CSVs
    pd.DataFrame(phase2_rows).to_csv(V3_DIR / "phase2/calibration_comparison.csv", index=False)
    (V3_DIR / "phase2/frozen_calibrators.json").write_text(json.dumps(frozen_calibrators, indent=2), encoding="utf-8")
    p3_df = pd.DataFrame(phase3_rows)
    p3_df.to_csv(V3_DIR / "phase3/coverage_control_results.csv", index=False)
    pd.DataFrame(aurc_rows).to_csv(V3_DIR / "phase3/aurc_comparison.csv", index=False)
    pd.DataFrame(phase4_root_rows).to_csv(V3_DIR / "phase4/e3_root_cause_diagnostics.csv", index=False)
    pd.DataFrame(group_confusion_rows).to_csv(V3_DIR / "phase4/group_confusion_summary.csv", index=False)

    # Phase 5: Group-clustered paired bootstrap at matched coverage (Protocol B)
    h3_rows = []
    rng = np.random.default_rng(20261214)
    for exp in DIRECTIONS:
        seeds_data = target_store[exp]
        groups = seeds_data[0]["groups"]
        uniq_g, g_inv = np.unique(groups, return_inverse=True)
        n_g = len(uniq_g)

        # Pre-aggregate per-group counts for each seed & method & level
        for level in LEVELS:
            for cand in ("qacs_original", "logistic_group", "isotonic_group_class"):
                for base in ("random", "confidence"):
                    # Compute point estimates averaged across 3 seeds
                    seed_diffs_err = []
                    seed_diffs_fpr = []
                    seed_diffs_rec = []
                    # Per-group arrays per seed: [n_g]
                    cand_stats = []
                    base_stats = []
                    for sd in seeds_data:
                        yt = sd["y_true"]
                        yp = sd["y_pred"]
                        mc = sd["masks"][f"B_{cand}_{level}"]
                        mb = sd["masks"][f"B_{base}_{level}"]

                        def grp_counts(mask):
                            n_acc = np.bincount(g_inv, weights=mask.astype(np.float64), minlength=n_g)
                            err = np.bincount(g_inv, weights=(mask & (yt != yp)).astype(np.float64), minlength=n_g)
                            ben = np.bincount(g_inv, weights=(mask & (yt == 0)).astype(np.float64), minlength=n_g)
                            fp = np.bincount(g_inv, weights=(mask & (yt == 0) & (yp == 1)).astype(np.float64), minlength=n_g)
                            atk = np.bincount(g_inv, weights=(mask & (yt == 1)).astype(np.float64), minlength=n_g)
                            tp = np.bincount(g_inv, weights=(mask & (yt == 1) & (yp == 1)).astype(np.float64), minlength=n_g)
                            return n_acc, err, ben, fp, atk, tp

                        cs = grp_counts(mc)
                        bs = grp_counts(mb)
                        cand_stats.append(cs)
                        base_stats.append(bs)
                        seed_diffs_err.append((cs[1].sum() / cs[0].sum()) - (bs[1].sum() / bs[0].sum()))
                        seed_diffs_fpr.append((cs[3].sum() / cs[2].sum()) - (bs[3].sum() / bs[2].sum()))
                        seed_diffs_rec.append((cs[5].sum() / cs[4].sum()) - (bs[5].sum() / bs[4].sum()))

                    obs_err = float(np.mean(seed_diffs_err))
                    obs_fpr = float(np.mean(seed_diffs_fpr))
                    obs_rec = float(np.mean(seed_diffs_rec))

                    # Group-clustered bootstrap (shared group weights across seeds & methods)
                    boot_err = np.empty(RNG_N_BOOT, dtype=np.float64)
                    boot_fpr = np.empty(RNG_N_BOOT, dtype=np.float64)
                    for b in range(RNG_N_BOOT):
                        gw = rng.multinomial(n_g, np.full(n_g, 1.0 / n_g)).astype(np.float64)
                        e_diffs, f_diffs = [], []
                        for s_idx in range(len(seeds_data)):
                            cs = cand_stats[s_idx]
                            bs = base_stats[s_idx]
                            c_err = (cs[1] @ gw) / max(1.0, (cs[0] @ gw))
                            b_err = (bs[1] @ gw) / max(1.0, (bs[0] @ gw))
                            c_fpr = (cs[3] @ gw) / max(1.0, (cs[2] @ gw))
                            b_fpr = (bs[3] @ gw) / max(1.0, (bs[2] @ gw))
                            e_diffs.append(c_err - b_err)
                            f_diffs.append(c_fpr - b_fpr)
                        boot_err[b] = np.mean(e_diffs)
                        boot_fpr[b] = np.mean(f_diffs)

                    def ci_and_p(obs, boot):
                        lo, hi = np.percentile(boot, [2.5, 97.5])
                        centered = boot - boot.mean()
                        p = (1.0 + np.sum(np.abs(centered) >= abs(obs))) / (RNG_N_BOOT + 1.0)
                        return float(lo), float(hi), float(p)

                    err_lo, err_hi, err_p = ci_and_p(obs_err, boot_err)
                    fpr_lo, fpr_hi, fpr_p = ci_and_p(obs_fpr, boot_fpr)
                    for endpoint, obs, lo, hi, p in (
                        ("selective_risk", obs_err, err_lo, err_hi, err_p),
                        ("fpr_accepted", obs_fpr, fpr_lo, fpr_hi, fpr_p),
                    ):
                        h3_rows.append({
                            "experiment": exp,
                            "level": level,
                            "candidate": cand,
                            "baseline": base,
                            "endpoint": endpoint,
                            "diff_pp": obs * 100.0,
                            "ci95_lo_pp": lo * 100.0,
                            "ci95_hi_pp": hi * 100.0,
                            "p_raw": p,
                            "attack_recall_diff_pp": obs_rec * 100.0,
                            "independent_cohorts_n": 1,
                        })

    h3_df = pd.DataFrame(h3_rows)
    # Holm-Bonferroni correction across all contrasts
    m_tests = len(h3_df)
    order = np.argsort(h3_df["p_raw"].to_numpy())
    p_sorted = h3_df["p_raw"].to_numpy()[order]
    adj_sorted = np.minimum(1.0, np.maximum.accumulate(p_sorted * (m_tests - np.arange(m_tests))))
    p_holm = np.empty(m_tests, dtype=np.float64)
    p_holm[order] = adj_sorted
    h3_df["p_holm"] = p_holm
    h3_df["h3_scientific_status"] = "inconclusive (single cohort per direction; no independent external capture)"
    h3_df.to_csv(V3_DIR / "phase5/independent_h3_results.csv", index=False)

    # Generate risk-coverage figure
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=False)
    for ax, exp in zip(axes, DIRECTIONS):
        sub = p3_df[(p3_df["protocol"] == "B_fixed_ranking") & (p3_df["experiment"] == exp)]
        grp = sub.groupby(["method", "level"])["selective_risk"].mean().unstack("level")
        for mname in ("qacs_original", "logistic_group", "isotonic_group_class", "confidence", "random"):
            if mname in grp.index:
                ax.plot([70, 80, 90], grp.loc[mname, [70, 80, 90]], marker="o", label=mname)
        ax.set_title(f"{exp} Fixed-Coverage Risk")
        ax.set_xlabel("Coverage (%)")
        ax.set_ylabel("Selective Risk (Accepted Error)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(V3_DIR / "figures/risk_coverage_v3.png", dpi=150)
    plt.close(fig)

    # Verify protected files unchanged
    protected_after = snapshot_protected_files()
    assert protected_before == protected_after, "Protected files were modified!"
    (V3_DIR / "manifests/protected_files_verification.json").write_text(
        json.dumps({
            "protected_file_count": len(protected_after),
            "all_unchanged": protected_before == protected_after,
        }, indent=2),
        encoding="utf-8",
    )
    print("V3 Gap 3 pipeline complete. Protected files verified:", len(protected_after))


if __name__ == "__main__":
    run_all()
