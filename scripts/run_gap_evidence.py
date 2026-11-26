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
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import sklearn
from scripts.run_pair import (
    evaluate_target_pair,
    load_harmonised_data,
    prepare_source_system,
    select_source_threshold,
)
from src.data.feature_mapping import load_mapping, resolve_common_features
from src.data.preprocessing import (
    apply_target,
    build_source_four_way,
    split_manifest,
)
from src.evaluation.ablation import run_ablations
from src.evaluation.metrics import classification_metrics
from src.evaluation.plotting import plot_attack_vs_budget, plot_xai_latency
from src.defense.selective_gate import compare_selective_methods, risk_coverage_curve
from src.evaluation.plotting import plot_rc
from src.models.calibration import ProbCalibrator
from src.utils.io import ensure_dir, git_commit_hash, load_yaml, save_json
from src.utils.leakage import leakage_report, reset_audit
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
        "supported_experiments": list(SUPPORTED_EXPERIMENTS),
        "blocked_experiments": list(BLOCKED_EXPERIMENTS),
        "blocked_reason": exp_cfg.get("blocked_reason", "ToN-IoT archive truncated"),
        "archive_integrity": {
            "cic": "crc_passed",
            "unsw": "stream_listing_passed_sha256_recorded_no_full_crc",
            "ton": "stream_listing_FAILED_truncated_BLOCKED",
        },
    }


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
    run_cfg["test_size_within"] = 0.0
    run_cfg["risk"] = {**exp_cfg.get("risk", {}), "shift_validation": False}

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

    data = load_harmonised_data(
        [src, tgt],
        run_cfg,
        ds_cfg,
        mapping,
        synthetic=synthetic,
        synthetic_rows=synthetic_rows,
        seed=seed,
        feature_set="legacy",
        archive_members_by_dataset=archive_members,
        write_sampling_report=False,
    )
    X_src, y_src, cats_src = data[src]
    X_tgt, y_tgt, cats_tgt = data[tgt]

    # --- Gap 7: four-way split + manifest ---
    cat_cols = [c for c in ["protocol"] if c in X_src.columns]
    num_cols = [c for c in X_src.columns if c not in cat_cols]
    source_groups = X_src.attrs.get("source_groups")
    if source_groups is not None:
        source_groups = np.asarray(source_groups)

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

    manifest = split_manifest(tag, seed, {
        "train": s_train, "calibration": s_cal,
        "selection": s_sel, "final_validation": s_fval,
    })
    save_json(manifest, processed_dir / f"{tag}_s{seed}_4way_split_manifest.json")

    # --- Fit model on training partition ---
    from sklearn.ensemble import RandomForestClassifier
    rf_params = {
        k: model_cfg["model"][k]
        for k in ("n_estimators", "max_depth", "min_samples_leaf")
        if k in model_cfg.get("model", {})
    }
    rf_params.update({"class_weight": "balanced", "random_state": seed, "n_jobs": -1})
    rf = RandomForestClassifier(**rf_params).fit(s_train.X, s_train.y)

    # --- Gap 7: calibrate on calibration partition only ---
    cal_method = run_cfg.get("calibration", {}).get("method", "isotonic")
    p_cal_raw = rf.predict_proba(s_cal.X)[:, 1]
    calibrator = ProbCalibrator(method=cal_method).fit(p_cal_raw, s_cal.y, s_cal)

    # --- Gap 7: select threshold on selection partition only ---
    p_sel_raw = rf.predict_proba(s_sel.X)[:, 1]
    p_sel = calibrator.predict(p_sel_raw)
    threshold = select_source_threshold(
        s_sel.y, p_sel,
        max_fpr=run_cfg.get("source_fpr_cap", 0.05),
        objective=run_cfg.get("threshold_objective", "macro_f1"),
    )

    # --- Final source validation check (never used for selection) ---
    p_fval_raw = rf.predict_proba(s_fval.X)[:, 1]
    p_fval = calibrator.predict(p_fval_raw)
    fval_metrics = classification_metrics(s_fval.y, p_fval, thr=threshold)
    save_json(
        {"experiment": exp_id, "seed": seed, "role": "final_source_validation",
         "threshold": threshold, "metrics": fval_metrics, "split_manifest": manifest},
        ROOT / "results" / "reports" / f"source_fval_{exp_id}_s{seed}.json",
    )

    # --- Apply frozen pipeline to target ---
    t_test = apply_target(pipe, X_tgt, y_tgt, tag=tgt)
    p_tgt_raw = rf.predict_proba(t_test.X)[:, 1]
    p_tgt = calibrator.predict(p_tgt_raw)

    # --- Build source bundle for gap evaluations ---
    # Use prepare_source_system for risk signals (U, D, V) on s_sel
    bundle = prepare_source_system(
        src, X_src, y_src, cats_src, seed, run_cfg, model_cfg,
        run_baselines=False, tune=False, save_models=True,
        processed_root=str(processed_dir),
        artifact_tag=tag,
    )

    stages = set()
    if 2 in gaps or 3 in gaps:
        stages.add("risk_engine")
    if 4 in gaps:
        stages.add("attacks")
    if 5 in gaps or 6 in gaps:
        stages.add("xai")

    res = evaluate_target_pair(
        exp_id, src, tgt, bundle, X_tgt, y_tgt,
        seed=seed, exp_cfg=run_cfg, stages=stages,
        make_plots=True, attack_categories=cats_tgt,
    )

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
        pd.DataFrame(all_ablations).to_csv(abl_path, index=False)
        print(f"\nGap 2: {len(all_ablations)} ablation rows -> {abl_path}")

    # --- Write Gap 3 evidence ---
    if all_selective and 3 in gaps:
        sel_path = ROOT / "results" / "tables" / "selective_results.csv"
        pd.DataFrame(all_selective).to_csv(sel_path, index=False)
        print(f"Gap 3: {len(all_selective)} selective rows -> {sel_path}")

    # --- Write Gap 4 evidence ---
    if all_attacks and 4 in gaps:
        atk_path = ROOT / "results" / "tables" / "attack_results.csv"
        pd.DataFrame(all_attacks).to_csv(atk_path, index=False)
        try:
            plot_attack_vs_budget(
                pd.DataFrame(all_attacks),
                str(ROOT / "results" / "graphs" / "attack_vs_budget.png"),
            )
        except Exception as e:
            print(f"  attack plot skipped: {e}")
        print(f"Gap 4: {len(all_attacks)} attack rows -> {atk_path}")

    # --- Write Gap 5 evidence ---
    if all_xai_rel and 5 in gaps:
        rel_path = ROOT / "results" / "tables" / "shap_reliability.csv"
        rel_df = pd.DataFrame(all_xai_rel)
        rel_df.to_csv(rel_path, index=False)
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
        print(f"Gap 5: {len(all_xai_rel)} SHAP rows -> {rel_path}")

    # --- Write Gap 6 evidence ---
    if all_xai_lat and 6 in gaps:
        lat_path = ROOT / "results" / "tables" / "xai_latency.csv"
        lat_df = pd.DataFrame(all_xai_lat)
        lat_df.to_csv(lat_path, index=False)
        try:
            plot_xai_latency(
                lat_df,
                str(ROOT / "results" / "graphs" / "xai_latency.png"),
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
