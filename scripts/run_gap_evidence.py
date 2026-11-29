"""Evidence runner for Gaps 2-7 across supported experiments and seeds.

Produces per-gap evidence artifacts required by the traceability matrix:
  Gap 2  -> results/tables/ablation_results.csv        (A1-A7 x E1,E3 x seeds)
  Gap 3  -> results/tables/selective_results.csv       (RF/U-only/QACS x coverages)
             results/graphs/risk_coverage_<exp>.png
  Gap 4  -> results/tables/attack_results.csv          (transfer/score/label x budgets)
             results/graphs/attack_vs_budget.png
  Gap 5  -> results/tables/shap_reliability.csv        (4 conditions x 4 dimensions)
  Gap 6  -> results/tables/xai_latency.csv             (3 strategies x latency/memory)
             results/graphs/xai_latency.png
  Gap 7  -> results/reports/<exp>_s<seed>_leakage_audit.json
             results/processed/<tag>_s<seed>_4way_*_idx.npy
             results/processed/<tag>_s<seed>_4way_split_manifest.json

Only E1 (CIC->UNSW) and E3 (UNSW->CIC) are run; E2/E4/E5/E6 are blocked
until the ToN-IoT archive passes integrity checks.

Usage:
    python scripts/run_gap_evidence.py
    python scripts/run_gap_evidence.py --experiments E1 --seeds 11
    python scripts/run_gap_evidence.py --synthetic          # smoke test, no real data
    python scripts/run_gap_evidence.py --gaps 2 3           # subset of gaps
"""

import argparse
import json
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import sklearn
warnings.filterwarnings(
    "ignore",
    message=".*sklearn.utils.parallel.delayed.*",
    category=UserWarning,
)
from scripts.run_pair import (
    evaluate_target_pair,
    load_harmonised_data,
    select_source_threshold,
)
from src.data.feature_mapping import load_mapping
from src.data.preprocessing import (
    build_source_four_way,
    split_manifest,
)
from src.evaluation.metrics import classification_metrics
from src.evaluation.plotting import (
    plot_attack_vs_budget,
    plot_attack_validity,
    plot_attack_success_by_seed,
    plot_attack_success_by_experiment,
    plot_shap_reliability,
    plot_shap_stability_by_condition,
    plot_shap_fidelity_by_condition,
    plot_xai_latency,
    plot_xai_latency_by_seed,
    plot_xai_capture,
)
from src.defense.selective_gate import (
    evaluate_selective,
)
from src.defense.constraints import ConstraintValidator
from src.defense.domain_score import AEDomainScore, KNNDomainScore
from src.defense.risk_fusion import calibrate_weights_and_tau
from src.defense.uncertainty import uncertainty
from src.explainability.explanation_trigger import choose_tau_e
from src.models.calibration import ProbCalibrator
from src.qacs import QACSConfig, QACSIDS
from src.utils.io import ensure_dir, git_commit_hash, load_yaml, save_json
from src.utils.leakage import audit, leakage_report, require_source, reset_audit
from src.utils.seed import set_seed

ROOT = Path(__file__).resolve().parent.parent

SUPPORTED_EXPERIMENTS = {"E1": ("cic", "unsw"), "E3": ("unsw", "cic")}
BLOCKED_EXPERIMENTS = {"E2", "E4", "E5", "E6"}
FROZEN_SEEDS = [11, 22, 42]
ALL_GAPS = [2, 3, 4, 5, 6, 7]


def _run_metadata(exp_cfg: dict, ds_cfg: dict) -> dict:
    return {
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "git_commit": git_commit_hash(),
        "source_fpr_cap": exp_cfg.get("source_fpr_cap"),
        "seeds": FROZEN_SEEDS,
        "sampling_seed": 11,
        "supported_experiments": list(SUPPORTED_EXPERIMENTS),
        "blocked_experiments": list(BLOCKED_EXPERIMENTS),
        "blocked_reason": exp_cfg.get("blocked_reason", "ToN-IoT archive truncated"),
        "archive_integrity": {
            "cic": "crc_passed",
            "unsw": "stream_listing_passed_sha256_recorded_no_full_crc",
            "ton": "stream_listing_FAILED_truncated_BLOCKED",
        },
    }


def _merge_table(path: Path, rows: list[dict], keys: list[str]) -> pd.DataFrame:
    """Append run rows while replacing only matching experiment/seed evidence."""
    incoming = pd.DataFrame(rows)
    if path.exists():
        existing = pd.read_csv(path)
        combined = pd.concat([existing, incoming], ignore_index=True)
    else:
        combined = incoming
    if not combined.empty:
        combined = combined.drop_duplicates(subset=keys, keep="last")
    combined.to_csv(path, index=False)
    return combined


def run_one(
    exp_id: str,
    src: str,
    tgt: str,
    seed: int,
    exp_cfg: dict,
    ds_cfg: dict,
    model_cfg: dict,
    mapping: dict,
    gaps: set[int],
    synthetic: bool,
    synthetic_rows: int,
) -> dict:
    """Run one (experiment, seed) and return all gap result rows."""
    set_seed(seed)
    reset_audit()

    run_cfg = dict(exp_cfg)
    run_cfg["_synthetic"] = synthetic
    run_cfg["test_size_within"] = 0.0
    run_cfg["risk"] = {**exp_cfg.get("risk", {}), "shift_validation": False}
    if synthetic:
        run_cfg["attacks"] = {
            **exp_cfg.get("attacks", {}),
            "n_flows": 20,
            "substitute_epochs": 3,
        }

    # --- Load data ---
    archive_members = {}
    if src == "unsw":
        archive_members[src] = ds_cfg["datasets"]["unsw"].get(
            "source_archive_members", ds_cfg["datasets"]["unsw"].get("archive_members")
        )
    if tgt == "unsw":
        archive_members[tgt] = ds_cfg["datasets"]["unsw"].get(
            "target_archive_members", ds_cfg["datasets"]["unsw"].get("archive_members")
        )

    sample_seed = 11
    source_data = load_harmonised_data(
        [src],
        run_cfg,
        ds_cfg,
        mapping,
        synthetic=synthetic,
        synthetic_rows=synthetic_rows,
        seed=sample_seed,
        feature_set="legacy",
        archive_members_by_dataset=archive_members,
        write_sampling_report=False,
    )
    X_src, y_src, cats_src = source_data[src]

    # --- Gap 7: four-way split + manifest ---
    cat_cols = [c for c in ["protocol"] if c in X_src.columns]
    num_cols = [c for c in X_src.columns if c not in cat_cols]
    source_groups = X_src.attrs.get("source_groups")
    if source_groups is not None:
        source_groups = np.asarray(source_groups)
    else:
        source_groups = pd.util.hash_pandas_object(X_src, index=False).to_numpy()

    processed_dir = Path(ds_cfg.get("processed_root", "results/processed"))
    tag = f"{exp_id}_{src}"

    pipe, s_train, s_cal, s_sel, s_fval = build_source_four_way(
        X_src, y_src, num_cols, cat_cols,
        seed=seed,
        train_size=0.6, cal_size=0.1, sel_size=0.1,
        groups=source_groups,
        save_dir=processed_dir,
        tag=tag,
    )

    split_indices = {
        name: np.load(processed_dir / f"{tag}_s{seed}_4way_{suffix}_idx.npy")
        for name, suffix in (
            ("train", "train"),
            ("calibration", "cal"),
            ("selection", "sel"),
            ("final_validation", "fval"),
        )
    }
    manifest = split_manifest(
        tag,
        seed,
        {
            "train": s_train,
            "calibration": s_cal,
            "selection": s_sel,
            "final_validation": s_fval,
        },
        groups={name: source_groups[idx] for name, idx in split_indices.items()},
    )
    save_json(manifest, processed_dir / f"{tag}_s{seed}_4way_split_manifest.json")

    # --- Fit model on training partition ---
    from sklearn.ensemble import RandomForestClassifier
    model_start = time.perf_counter()
    rf_params = {
        k: model_cfg["model"][k]
        for k in ("n_estimators", "max_depth", "min_samples_leaf")
        if k in model_cfg.get("model", {})
    }
    rf_params.update({"class_weight": "balanced", "random_state": seed, "n_jobs": 1})
    rf = RandomForestClassifier(**rf_params).fit(s_train.X, s_train.y)
    training_time_s = time.perf_counter() - model_start

    # --- Gap 7: calibrate on calibration partition only ---
    cal_method = run_cfg.get("calibration", {}).get("method", "isotonic")
    p_cal_raw = rf.predict_proba(s_cal.X)[:, 1]
    calibrator = ProbCalibrator(method=cal_method).fit(p_cal_raw, s_cal.y, s_cal)
    p_cal = calibrator.predict(p_cal_raw)

    # --- Gap 7: select threshold on selection partition only ---
    p_sel_raw = rf.predict_proba(s_sel.X)[:, 1]
    p_sel = calibrator.predict(p_sel_raw)
    require_source(s_sel, "classification_threshold_selection")
    threshold = select_source_threshold(
        s_sel.y, p_sel,
        max_fpr=run_cfg.get("source_fpr_cap", 0.05),
        objective=run_cfg.get("threshold_objective", "macro_f1"),
    )

    # --- Final source validation check (never used for selection) ---
    p_fval_raw = rf.predict_proba(s_fval.X)[:, 1]
    p_fval = calibrator.predict(p_fval_raw)
    fval_metrics = classification_metrics(s_fval.y, p_fval, thr=threshold)
    audit("final_evaluation", s_fval)

    # Freeze all risk and explanation parameters on source selection only.
    risk_cfg = run_cfg.get("risk", {})
    if risk_cfg.get("domain_score", "knn") == "ae":
        domain = AEDomainScore(seed=seed).fit(s_train, s_sel)
    else:
        domain = KNNDomainScore(
            k=int(risk_cfg.get("knn_k", 5)),
            max_ref=int(risk_cfg.get("max_ref", 50_000)),
            seed=seed,
        ).fit(s_train, s_sel)
    validator = ConstraintValidator(str(ROOT / "configs" / "constraints.yaml"))
    U_sel = uncertainty(p_sel)
    D_sel = domain.score(s_sel.X)
    V_sel, hard_sel = validator.score(s_sel.raw)
    correct_sel = (p_sel >= threshold).astype(int) == s_sel.y
    risk_fit = calibrate_weights_and_tau(
        U_sel,
        D_sel,
        V_sel,
        hard_sel,
        correct_sel,
        s_sel,
        target_coverage=float(risk_cfg.get("target_coverage", 0.8)),
        step=float(risk_cfg.get("simplex_step", 0.1)),
    )
    risk_weights = risk_fit["weights"]
    R_sel = (
        risk_weights[0] * U_sel
        + risk_weights[1] * D_sel
        + risk_weights[2] * V_sel
    )
    tau_e = choose_tau_e(
        R_sel,
        hard_sel,
        s_sel,
        budget=float(run_cfg.get("xai", {}).get("tau_e_budget", 0.2)),
    )
    system = QACSIDS(
        pipe,
        rf,
        calibrator,
        uncertainty,
        domain,
        validator,
        QACSConfig(
            weights=tuple(risk_weights),
            tau=float(risk_fit["tau"]),
            tau_e=tau_e,
            threshold=threshold,
        ),
    )
    bundle = {
        "system": system,
        "s_train": s_train,
        "s_val": s_sel,
        "U_val": U_sel,
        "D_val": D_sel,
        "V_val": V_sel,
        "hard_val": hard_sel,
        "correct_val": correct_sel,
        "source_member_counts": X_src.attrs.get("source_member_counts", {}),
    }

    U_fval = uncertainty(p_fval)
    D_fval = domain.score(s_fval.X)
    V_fval, hard_fval = validator.score(s_fval.raw)
    R_fval = (
        risk_weights[0] * U_fval
        + risk_weights[1] * D_fval
        + risk_weights[2] * V_fval
    )
    fval_selective_metrics = evaluate_selective(
        s_fval.y,
        p_fval,
        R_fval,
        hard_fval,
        float(risk_fit["tau"]),
        threshold=threshold,
    )
    source_validation = {
        "experiment": exp_id,
        "seed": seed,
        "role": s_fval.role,
        "threshold": threshold,
        "risk_weights": list(risk_weights),
        "risk_threshold": float(risk_fit["tau"]),
        "explanation_threshold": tau_e,
        "classification_metrics": fval_metrics,
        "selective_metrics": fval_selective_metrics,
    }
    save_json(
        source_validation,
        ROOT / "results" / "reports" / f"source_fval_{exp_id}_s{seed}.json",
    )
    run_dir = ROOT / "results" / "runs" / "gap_evidence" / f"{exp_id}_s{seed}"
    run_metadata = {
        "experiment": exp_id,
        "source": src,
        "target": tgt,
        "seed": seed,
        "sampling_seed": sample_seed,
        "command": sys.argv,
        "features": list(X_src.columns),
        "model_parameters": rf.get_params(),
        "training_time_s": training_time_s,
        "calibration_method": cal_method,
        "threshold_objective": run_cfg.get("threshold_objective"),
        "source_fpr_cap": run_cfg.get("source_fpr_cap"),
        "threshold": threshold,
        "risk_weights": list(risk_weights),
        "risk_threshold": float(risk_fit["tau"]),
        "explanation_threshold": tau_e,
        "split_manifest": manifest,
        "source_final_validation": source_validation,
        "archive_members": archive_members,
        "archive_integrity": _run_metadata(exp_cfg, ds_cfg)["archive_integrity"],
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "git_commit": git_commit_hash(),
    }
    system.save_bundle(run_dir / "model", metadata=run_metadata)
    save_json(run_metadata, run_dir / "run.json")
    source_prediction_parts = []
    for role, split, probabilities in (
        ("calibration", s_cal, p_cal),
        ("selection", s_sel, p_sel),
        ("final_validation", s_fval, p_fval),
    ):
        source_prediction_parts.append(
            pd.DataFrame(
                {
                    "experiment": exp_id,
                    "seed": seed,
                    "partition": role,
                    "actual_label": split.y,
                    "attack_probability": probabilities,
                    "predicted_label": (probabilities >= threshold).astype(int),
                    "threshold": threshold,
                }
            )
        )
    pd.concat(source_prediction_parts, ignore_index=True).to_csv(
        run_dir / "source_predictions.csv", index=False
    )

    # Source model/risk configuration is frozen; only now read target rows.
    target_data = load_harmonised_data(
        [tgt],
        run_cfg,
        ds_cfg,
        mapping,
        synthetic=synthetic,
        synthetic_rows=synthetic_rows,
        seed=sample_seed,
        feature_set="legacy",
        archive_members_by_dataset=archive_members,
        write_sampling_report=False,
    )
    X_tgt, y_tgt, cats_tgt = target_data[tgt]

    stages = set()
    if 2 in gaps or 3 in gaps:
        stages.add("risk_engine")
    if 4 in gaps or 5 in gaps:
        stages.add("attacks")
    if 5 in gaps or 6 in gaps:
        stages.add("xai")

    res = evaluate_target_pair(
        exp_id, src, tgt, bundle, X_tgt, y_tgt,
        seed=seed, exp_cfg=run_cfg, stages=stages,
        make_plots=True, attack_categories=cats_tgt,
    )
    res["main_row"]["data_mode"] = "synthetic" if synthetic else "real"
    data_mode = "synthetic" if synthetic else "real"
    for row_collection in (
        res["ablation_rows"],
        res["selective_rows"],
        res["attack_rows"],
        res["xai_rel_rows"],
        res["xai_lat_rows"],
    ):
        for row in row_collection:
            row["data_mode"] = data_mode

    # --- Gap 7: leakage audit (fail hard on violation) ---
    audit_path = ROOT / "results" / "reports" / f"{exp_id}_s{seed}_leakage_audit.json"
    passed = leakage_report(audit_path)
    if not passed:
        raise RuntimeError(
            f"LEAKAGE AUDIT FAILED: {exp_id} seed={seed}. "
            f"See {audit_path} for violations."
        )

    return {
        "ablation_rows": res["ablation_rows"],
        "selective_rows": res["selective_rows"],
        "attack_rows": res["attack_rows"],
        "xai_rel_rows": res["xai_rel_rows"],
        "xai_lat_rows": res["xai_lat_rows"],
        "main_row": res["main_row"],
        "manifest": manifest,
        "leakage_passed": passed,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Gap 2-7 evidence runner.")
    ap.add_argument("--experiments", nargs="+", default=list(SUPPORTED_EXPERIMENTS),
                    choices=list(SUPPORTED_EXPERIMENTS))
    ap.add_argument("--seeds", nargs="+", type=int, default=FROZEN_SEEDS)
    ap.add_argument("--gaps", nargs="+", type=int, default=ALL_GAPS,
                    choices=ALL_GAPS)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--synthetic-rows", type=int, default=2000)
    args = ap.parse_args()

    gaps = set(args.gaps)

    exp_cfg = load_yaml(ROOT / "configs" / "experiment_config.yaml")
    ds_cfg = load_yaml(ROOT / "configs" / "dataset_config.yaml")
    model_cfg = load_yaml(ROOT / "configs" / "model_config.yaml")
    mapping = load_mapping(str(ROOT / "configs" / "feature_mapping.yaml"))

    for d in ("results/tables", "results/graphs", "results/reports",
              "results/processed", "results/runs"):
        ensure_dir(ROOT / d)

    # Record run metadata
    meta = _run_metadata(exp_cfg, ds_cfg)
    save_json(meta, ROOT / "results" / "runs" / "gap_evidence_meta.json")

    # Warn about blocked experiments
    for blocked in BLOCKED_EXPERIMENTS:
        if blocked in (args.experiments or []):
            print(f"WARNING: {blocked} is blocked (ToN-IoT archive truncated). Skipping.")

    all_ablations, all_selective, all_attacks = [], [], []
    all_xai_rel, all_xai_lat, all_main = [], [], []

    for exp_id in args.experiments:
        if exp_id in BLOCKED_EXPERIMENTS:
            continue
        src, tgt = SUPPORTED_EXPERIMENTS[exp_id]
        for seed in args.seeds:
            print(f"\n[{exp_id} seed={seed}] Starting ...", flush=True)
            t0 = time.perf_counter()
            try:
                result = run_one(
                    exp_id, src, tgt, seed,
                    exp_cfg, ds_cfg, model_cfg, mapping,
                    gaps=gaps,
                    synthetic=args.synthetic,
                    synthetic_rows=args.synthetic_rows,
                )
                elapsed = time.perf_counter() - t0
                all_ablations.extend(result["ablation_rows"])
                all_selective.extend(result["selective_rows"])
                all_attacks.extend(result["attack_rows"])
                all_xai_rel.extend(result["xai_rel_rows"])
                all_xai_lat.extend(result["xai_lat_rows"])
                all_main.append(result["main_row"])
                mr = result["main_row"]
                print(
                    f"  [{exp_id} seed={seed}] done in {elapsed:.1f}s | "
                    f"Macro-F1={mr.get('macro_f1', float('nan')):.4f} "
                    f"attack_recall={mr.get('attack_recall', float('nan')):.4f} "
                    f"FPR={mr.get('fpr', float('nan')):.4f} "
                    f"leakage={'PASS' if result['leakage_passed'] else 'FAIL'}"
                )
            except Exception as exc:
                print(f"  ERROR [{exp_id} seed={seed}]: {exc}")
                raise

    # --- Write Gap 2 evidence ---
    if all_ablations and 2 in gaps:
        abl_path = ROOT / "results" / "tables" / "ablation_results.csv"
        all_ablations_df = _merge_table(
            abl_path,
            all_ablations,
            ["experiment", "seed", "ablation", "mode", "target_coverage"],
        )
        print(f"\nGap 2: {len(all_ablations)} ablation rows -> {abl_path}")

    # --- Write Gap 3 evidence ---
    if all_selective and 3 in gaps:
        sel_path = ROOT / "results" / "tables" / "selective_results.csv"
        all_selective_df = _merge_table(
            sel_path,
            all_selective,
            ["experiment", "seed", "method", "target_coverage"],
        )
        print(f"Gap 3: {len(all_selective)} selective rows -> {sel_path}")

    # --- Write Gap 4 evidence ---
    if all_attacks and 4 in gaps:
        atk_path = ROOT / "results" / "tables" / "attack_results.csv"
        all_attacks_df = _merge_table(
            atk_path,
            all_attacks,
            ["experiment", "seed", "attack_type", "budget"],
        )
        validity_rows = []
        for _, row in all_attacks_df.iterrows():
            tot = int(row.get("valid_count", 0)) + int(row.get("invalid_count", 0))
            validity_rows.append({
                "experiment": row["experiment"],
                "seed": row["seed"],
                "attack_type": row["attack_type"],
                "budget": row["budget"],
                "valid_count": int(row.get("valid_count", 0)),
                "invalid_count": int(row.get("invalid_count", 0)),
                "valid_perturbation_rate": float(row.get("valid_perturbation_rate", 0.0)),
                "n_flows": int(row.get("n_flows", 0)),
                "total_attempted": tot,
            })
        pd.DataFrame(validity_rows).to_csv(
            ROOT / "results" / "tables" / "attack_validity.csv", index=False
        )
        summary_rows = []
        for (exp, seed), grp in all_attacks_df.groupby(["experiment", "seed"]):
            summary_rows.append({
                "experiment": exp,
                "seed": seed,
                "n_attack_rows": len(grp),
                "mean_evasion_rate_valid": float(grp["evasion_rate_valid"].mean()),
                "mean_inspect_rate": float(grp["inspect_rate"].mean()),
                "mean_valid_perturbation_rate": float(grp["valid_perturbation_rate"].mean()),
                "max_mean_queries": float(grp["mean_queries"].max()),
            })
        pd.DataFrame(summary_rows).to_csv(
            ROOT / "results" / "tables" / "attack_summary.csv", index=False
        )
        try:
            plot_attack_vs_budget(
                all_attacks_df,
                str(ROOT / "results" / "graphs" / "attack_vs_budget.png"),
            )
            plot_attack_validity(
                all_attacks_df,
                str(ROOT / "results" / "graphs" / "valid_vs_invalid_perturbations.png"),
            )
            plot_attack_success_by_seed(
                all_attacks_df,
                str(ROOT / "results" / "graphs" / "attack_success_by_seed.png"),
            )
            plot_attack_success_by_experiment(
                all_attacks_df,
                str(ROOT / "results" / "graphs" / "attack_success_by_experiment.png"),
            )
        except Exception as e:
            print(f"  attack plot skipped: {e}")
        print(f"Gap 4: {len(all_attacks)} attack rows -> {atk_path}")

    # --- Write Gap 5 evidence ---
    if all_xai_rel and 5 in gaps:
        rel_path = ROOT / "results" / "tables" / "shap_reliability.csv"
        rel_df = _merge_table(
            rel_path, all_xai_rel, ["experiment", "seed", "condition"]
        )
        try:
            plot_shap_reliability(
                rel_df,
                str(ROOT / "results" / "graphs" / "shap_reliability.png"),
            )
            plot_shap_stability_by_condition(
                rel_df,
                str(ROOT / "results" / "graphs" / "shap_stability_by_condition.png"),
            )
            plot_shap_fidelity_by_condition(
                rel_df,
                str(ROOT / "results" / "graphs" / "shap_fidelity_by_condition.png"),
            )
        except Exception as e:
            raise RuntimeError(f"SHAP reliability plot generation failed: {e}") from e
        # Seed stability summary
        summary = rel_df.groupby(["experiment", "condition"]).agg(
            n_seeds=("seed", "count"),
            mean_stability_cosine=("stability_cosine", "mean"),
            std_stability_cosine=("stability_cosine", "std"),
            mean_fidelity_gap=("fidelity_gap", "mean"),
            std_fidelity_gap=("fidelity_gap", "std"),
        ).reset_index()
        summary.to_csv(
            ROOT / "results" / "tables" / "shap_reliability_summary.csv", index=False
        )
        pair_counts = rel_df.groupby(
            ["experiment", "seed", "condition"], as_index=False
        ).agg(
            n_samples=("n_samples", "sum"),
            n_matched_pairs=("n_matched_pairs", "sum"),
            invalid_pair_count=("invalid_pair_count", "sum"),
        )
        pair_counts.to_csv(
            ROOT / "results" / "tables" / "shap_pair_counts.csv", index=False
        )
        required_conditions = {"clean_source", "small_noise", "cross_benchmark", "valid_adversarial"}
        missing_rows = []
        for exp in ("E1", "E3"):
            for seed in (11, 22, 42):
                present = set(rel_df[
                    (rel_df["experiment"] == exp) & (rel_df["seed"] == seed)
                ]["condition"])
                for condition in sorted(required_conditions - present):
                    missing_rows.append({
                        "experiment": exp,
                        "seed": seed,
                        "missing_condition": condition,
                    })
        pd.DataFrame(missing_rows).to_csv(
            ROOT / "results" / "tables" / "shap_missing_conditions.csv", index=False
        )
        print(f"Gap 5: {len(all_xai_rel)} SHAP rows -> {rel_path}")

    # --- Write Gap 6 evidence ---
    if all_xai_lat and 6 in gaps:
        lat_path = ROOT / "results" / "tables" / "xai_latency.csv"
        lat_df = _merge_table(
            lat_path, all_xai_lat, ["experiment", "seed", "strategy"]
        )
        try:
            plot_xai_latency(
                lat_df,
                str(ROOT / "results" / "graphs" / "xai_latency.png"),
            )
            plot_xai_latency_by_seed(
                lat_df,
                str(ROOT / "results" / "graphs" / "xai_latency_by_seed.png"),
            )
        except Exception as e:
            print(f"  xai latency plot skipped: {e}")
        # Per-seed summary
        lat_summary = lat_df.groupby(["experiment", "strategy"]).agg(
            n_seeds=("seed", "count"),
            mean_shap_time_s=("shap_time_s", "mean"),
            std_shap_time_s=("shap_time_s", "std"),
            mean_pct_explained=("pct_explained", "mean"),
            mean_fidelity_gap=("fidelity_gap", "mean"),
        ).reset_index()
        lat_summary.to_csv(
            ROOT / "results" / "tables" / "xai_latency_summary.csv", index=False
        )
        capture = lat_df.groupby(
            ["experiment", "seed", "strategy"], as_index=False
        ).agg(
            pct_explained=("pct_explained", "mean"),
            inspect_captured_by_risk_trigger=("inspect_captured_by_risk_trigger", "mean"),
            speedup_vs_always_on=("speedup_vs_always_on", "mean"),
        )
        capture.to_csv(
            ROOT / "results" / "tables" / "xai_capture.csv", index=False
        )
        try:
            plot_xai_capture(
                capture,
                str(ROOT / "results" / "graphs" / "xai_capture_vs_budget.png"),
            )
        except Exception as e:
            raise RuntimeError(f"XAI capture plot generation failed: {e}") from e
        print(f"Gap 6: {len(all_xai_lat)} XAI latency rows -> {lat_path}")

    # --- Write Gap 7 evidence summary ---
    if 7 in gaps:
        import glob
        audit_files = glob.glob(
            str(ROOT / "results" / "reports" / "*_leakage_audit.json")
        )
        audit_summary = []
        for f in sorted(audit_files):
            with open(f, encoding="utf-8") as fh:
                data = json.load(fh)
            audit_summary.append({
                "file": Path(f).name,
                "passed": data["passed"],
                "n_events": data["n_events"],
                "n_violations": len(data.get("violations", [])),
            })
        if audit_summary:
            pd.DataFrame(audit_summary).to_csv(
                ROOT / "results" / "tables" / "leakage_audit_summary.csv", index=False
            )
            all_pass = all(r["passed"] for r in audit_summary)
            print(
                f"Gap 7: {len(audit_summary)} audit files, "
                f"all_passed={all_pass} -> results/tables/leakage_audit_summary.csv"
            )

    # --- Write main results ---
    if all_main:
        main_path = ROOT / "results" / "tables" / "main_results.csv"
        new_df = pd.DataFrame(all_main)
        if main_path.exists():
            prev = pd.read_csv(main_path)
            replaced = set(zip(new_df["experiment"].astype(str), new_df["seed"].astype(int)))
            keep = [
                (str(e), int(s)) not in replaced
                for e, s in zip(prev["experiment"], prev["seed"])
            ]
            new_df = pd.concat([prev.loc[keep], new_df], ignore_index=True)
        new_df.to_csv(main_path, index=False)

    # --- Blocked experiment notice ---
    print("\n--- Blocked experiments (ToN-IoT archive truncated) ---")
    for b in sorted(BLOCKED_EXPERIMENTS):
        print(f"  {b}: BLOCKED — replace and verify ToN-IoT archive before running")

    print("\nDone. Run scripts/check_outputs.py to verify all required artifacts exist.")


if __name__ == "__main__":
    main()
