"""Evidence runner for Gaps 2-7 across E1-E6 and frozen seeds.

Produces per-gap evidence artifacts required by the traceability matrix:
  Gap 2  -> results/tables/ablation_results.csv        (A1-A7 x E1-E6 x seeds)
  Gap 3  -> results/tables/selective_results.csv       (RF/U-only/QACS x coverages)
             results/graphs/risk_coverage_<exp>.png
  Gap 4  -> results/tables/robustness_quality.csv      (200 matched valid mild-noise pairs)
             results/tables/attack_results.csv          (transfer/score/label x budgets)
             results/graphs/attack_vs_budget.png
  Gap 5  -> results/tables/shap_reliability.csv        (4 conditions x 4 dimensions)
  Gap 6  -> results/tables/xai_latency.csv             (3 strategies x latency/memory)
             results/graphs/xai_latency.png
  Gap 7  -> results/reports/<exp>_s<seed>_leakage_audit.json
             results/runs/gap_evidence/<pair>/<id>/processed/<tag>_s<seed>_4way_*_idx.npy
             results/runs/gap_evidence/<pair>/<id>/processed/<tag>_s<seed>_4way_split_manifest.json

ToN-IoT directions use only the separately CRC-verified processed-network
archive. The truncated raw ToN-IoT archive remains blocked.

Usage:
    python scripts/run_gap_evidence.py
    python scripts/run_gap_evidence.py --experiments E1 --seeds 11
    python scripts/run_gap_evidence.py --synthetic          # smoke test, no real data
    python scripts/run_gap_evidence.py --gaps 2 3           # subset of gaps
"""

import argparse
import hashlib
import json
import platform
import sys
import time
import uuid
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
from src.data.feature_mapping import load_mapping, resolve_common_features
from src.data.preprocessing import (
    build_source_four_way,
    inspect_split_bundle,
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
from src.evaluation.cohort_evidence import check_shap_lineage, feature_reports, sample_digest
from src.utils.io import ensure_dir, git_commit_hash, load_yaml, save_json
from src.utils.run_evidence import (
    complete_run, configured_forest, freeze_output, freeze_tables, verify_forest,
)
from src.utils.experiment_manifest import (
    json_value,
    create_manifest,
    register_output,
    save_manifest,
    update_status,
    validate_manifest,
)
from src.utils.leakage import audit, leakage_report, require_source, reset_audit
from src.utils.seed import set_seed

ROOT = Path(__file__).resolve().parent.parent

SUPPORTED_EXPERIMENTS = {
    "E1": ("cic", "unsw"),
    "E2": ("cic", "ton"),
    "E3": ("unsw", "cic"),
    "E4": ("unsw", "ton"),
    "E5": ("ton", "cic"),
    "E6": ("ton", "unsw"),
}
BLOCKED_EXPERIMENTS = set()
FROZEN_SEEDS = [11, 22, 42]
ALL_GAPS = [2, 3, 4, 5, 6, 7]
_ARCHIVE_HASH_CACHE: dict[str, tuple[int, int, str]] = {}
_DATASET_CACHE: dict[tuple, tuple] = {}


def _load_cached_dataset(
    ds_name: str,
    run_cfg: dict,
    ds_cfg: dict,
    mapping: dict,
    pair_features: list[str],
    archive_members: dict,
    synthetic: bool,
    synthetic_rows: int,
    sample_seed: int,
):
    key = (
        ds_name,
        tuple(pair_features),
        bool(synthetic),
        int(synthetic_rows) if synthetic else None,
        int(sample_seed),
        tuple(archive_members.get(ds_name) or []),
    )
    if key not in _DATASET_CACHE:
        loaded = load_harmonised_data(
            [ds_name],
            run_cfg,
            ds_cfg,
            mapping,
            synthetic=synthetic,
            synthetic_rows=synthetic_rows,
            seed=sample_seed,
            feature_set="legacy",
            features_by_dataset={ds_name: pair_features},
            archive_members_by_dataset=archive_members,
            write_sampling_report=False,
        )
        _DATASET_CACHE[key] = loaded[ds_name]
    X_ds, y_ds, cats_ds = _DATASET_CACHE[key]
    return X_ds.copy(), y_ds.copy(), (cats_ds.copy() if cats_ds is not None else None)


def _recorded_archives(
    ds_cfg: dict, datasets: tuple[str, str], synthetic: bool
) -> dict:
    """Load and verify recorded integrity metadata without extracting archives."""
    audit_path = ROOT / "results" / "dataset_audit" / "archive_integrity.csv"
    if not audit_path.exists():
        raise RuntimeError(f"Recorded archive integrity report is missing: {audit_path}")
    integrity_df = pd.read_csv(audit_path)
    records = {}
    for key in datasets:
        if key == "ton":
            dataset = ds_cfg["datasets"][key]
            foundation_audit = ROOT / dataset["integrity_source"]
            hash_source = ROOT / dataset["hash_source"]
            member_source = ROOT / "results" / "foundation" / "archive_audit" / "member_integrity.csv"
            for path in (foundation_audit, hash_source, member_source):
                if not path.exists():
                    raise RuntimeError(f"Processed ToN-IoT integrity evidence is missing: {path}")
            archive_rows = pd.read_csv(foundation_audit)
            archive_rows = archive_rows[archive_rows["dataset"] == dataset["integrity_key"]]
            hashes = pd.read_csv(hash_source)
            hashes = hashes[hashes["file_path"].astype(str).str.replace("\\", "/").eq(
                str(dataset["dir"]).replace("\\", "/")
            )]
            members = pd.read_csv(member_source)
            expected_members = {f"Network_dataset_{index}.csv" for index in range(1, 24)}
            members = members[
                (members["dataset"] == dataset["integrity_key"])
                & members["member"].astype(str).isin(expected_members)
            ]
            if len(archive_rows) != 1 or len(hashes) != 1:
                raise RuntimeError("Processed ToN-IoT archive requires one unique integrity/hash record.")
            record = archive_rows.iloc[0].to_dict()
            hash_record = hashes.iloc[0]
            recorded_sha256 = str(hash_record.get("sha256", "")).lower()
            if (
                record.get("status") != "valid"
                or record.get("integrity_check") != "central_dir_passed"
                or int(record.get("total_members", 0)) != 23
                or int(record.get("csv_members", 0)) != 23
                or int(hash_record.get("file_size", -1)) != int(record.get("bytes", -2))
                or len(members) != 23
                or set(members["member"].astype(str)) != expected_members
                or not members["check"].eq("crc_passed").all()
                or hash_record.get("artifact_type") != "dataset_archive"
                or hash_record.get("verification_status") != "present"
                or len(recorded_sha256) != 64
                or not all(char in "0123456789abcdef" for char in recorded_sha256)
            ):
                raise RuntimeError("Processed ToN-IoT archive/member integrity evidence is incomplete.")
            record.update(
                dataset_key=key,
                archive=str(dataset["dir"]),
                bytes=int(hash_record["file_size"]),
                sha256=recorded_sha256,
                status="valid",
                integrity_check="23_members_crc_passed",
            )
            if not synthetic:
                archive_path = ROOT / dataset["dir"]
                if not archive_path.is_file():
                    raise FileNotFoundError(f"Processed ToN-IoT archive is missing: {archive_path}")
                if archive_path.stat().st_size != int(record["bytes"]):
                    raise RuntimeError(
                        "Processed ToN-IoT archive size differs from the verified hash manifest."
                    )
                stat = archive_path.stat()
                cache_key = str(archive_path.resolve())
                cached = _ARCHIVE_HASH_CACHE.get(cache_key)
                if cached and cached[:2] == (stat.st_size, stat.st_mtime_ns):
                    actual_sha256 = cached[2]
                else:
                    digest = hashlib.sha256()
                    with archive_path.open("rb") as archive_file:
                        for block in iter(lambda: archive_file.read(1 << 20), b""):
                            digest.update(block)
                    actual_sha256 = digest.hexdigest()
                    _ARCHIVE_HASH_CACHE[cache_key] = (
                        stat.st_size, stat.st_mtime_ns, actual_sha256
                    )
                if actual_sha256.lower() != str(record["sha256"]).lower():
                    raise RuntimeError("Processed ToN-IoT SHA-256 differs from the verified manifest.")
            records[key] = record
            continue
        rows = integrity_df[integrity_df["dataset_key"] == key]
        if rows.empty:
            raise RuntimeError(f"No recorded archive integrity row for {key}.")
        record = rows.iloc[0].to_dict()
        if not synthetic:
            expected_check = {
                "cic": "crc_passed",
                "unsw": "stream_listing_passed",
            }.get(key)
            if record.get("status") != "valid" or record.get("integrity_check") != expected_check:
                raise RuntimeError(
                    f"Archive integrity status for {key} is not approved: "
                    f"{record.get('status')}/{record.get('integrity_check')}"
                )
            archive_path = ROOT / ds_cfg["datasets"][key]["dir"]
            if not archive_path.is_file():
                raise FileNotFoundError(f"Dataset archive is missing: {archive_path}")
            if archive_path.stat().st_size != int(record["bytes"]):
                raise RuntimeError(
                    f"Archive size changed since integrity report for {key}: "
                    f"{archive_path.stat().st_size} != {record['bytes']}"
                )
            if len(str(record.get("sha256", ""))) != 64:
                raise RuntimeError(f"Recorded SHA-256 is missing or invalid for {key}.")
            stat = archive_path.stat()
            cache_key = str(archive_path.resolve())
            cached = _ARCHIVE_HASH_CACHE.get(cache_key)
            if cached and cached[:2] == (stat.st_size, stat.st_mtime_ns):
                actual_sha256 = cached[2]
            else:
                digest = hashlib.sha256()
                with archive_path.open("rb") as archive_file:
                    for block in iter(lambda: archive_file.read(1 << 20), b""):
                        digest.update(block)
                actual_sha256 = digest.hexdigest()
                _ARCHIVE_HASH_CACHE[cache_key] = (
                    stat.st_size, stat.st_mtime_ns, actual_sha256
                )
            if actual_sha256.lower() != str(record["sha256"]).lower():
                raise RuntimeError(
                    f"Archive SHA-256 changed since integrity report for {key}: "
                    f"{actual_sha256} != {record['sha256']}"
                )
        records[key] = record
    return records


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
        "blocked_reason": exp_cfg.get("blocked_reason", "Raw ToN-IoT archive is truncated; processed network only."),
        "archive_integrity": {
            "cic": "crc_passed",
            "unsw": "stream_listing_passed_sha256_recorded_no_full_crc",
            "ton": "processed_network_23_members_crc_passed_sha256_verified",
            "ton_raw": "stream_listing_FAILED_truncated_BLOCKED",
        },
    }


def _combined_rows(path: Path, rows: list[dict], keys: list[str]) -> pd.DataFrame:
    """Append run rows while replacing only matching experiment/seed evidence."""
    incoming = pd.DataFrame(rows)
    if path.exists():
        existing = pd.read_csv(path)
        # A new run replaces its entire cohort. Never keep stale IDs from
        # an earlier run simply because individual record keys changed.
        if "run_id" in incoming:
            cohort = ["experiment", "seed"]
            replaced = pd.MultiIndex.from_frame(incoming[cohort].drop_duplicates())
            existing = existing.loc[~pd.MultiIndex.from_frame(existing[cohort]).isin(replaced)]
        combined = pd.concat([existing, incoming], ignore_index=True)
    else:
        combined = incoming
    if not combined.empty:
        combined = combined.drop_duplicates(subset=keys, keep="last")
    return combined


def _merge_table(path: Path, rows: list[dict], keys: list[str]) -> pd.DataFrame:
    combined = _combined_rows(path, rows, keys)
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
    active_manifests=None,
) -> dict:
    """Run one (experiment, seed) and return all gap result rows."""
    if SUPPORTED_EXPERIMENTS.get(exp_id) != (src, tgt):
        raise ValueError("Experiment and source/target roles disagree")
    rf = configured_forest(model_cfg, seed)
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
    if not synthetic and ({4, 5} & gaps):
        attack_cfg = run_cfg.get("attacks", {})
        if set(attack_cfg.get("types", [])) != {"transfer", "score", "label"}:
            raise RuntimeError("Frozen attack types must be transfer, score, and label.")
        if set(attack_cfg.get("budgets", [])) != {25, 50, 100, 250}:
            raise RuntimeError("Frozen attack budgets must be 25, 50, 100, and 250.")
        if int(attack_cfg.get("n_flows", 0)) != 200:
            raise RuntimeError("Real attack evidence requires exactly 200 flows per configuration.")
        if 5 in gaps and int(run_cfg.get("xai", {}).get("background", 0)) != 200:
            raise RuntimeError("SHAP evidence requires a fixed 200-row source background.")

    archive_metadata = _recorded_archives(ds_cfg, (src, tgt), synthetic)
    run_cfg["_archive_metadata"] = archive_metadata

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
    pair_features = resolve_common_features(mapping, [src, tgt], allow_unverified=synthetic)
    X_src, y_src, cats_src = _load_cached_dataset(
        src,
        run_cfg,
        ds_cfg,
        mapping,
        pair_features,
        archive_members,
        synthetic,
        synthetic_rows,
        sample_seed,
    )

    # --- Gap 7: four-way split + manifest ---
    cat_cols = [c for c in ["protocol"] if c in X_src.columns]
    num_cols = [c for c in X_src.columns if c not in cat_cols]
    source_groups = X_src.attrs.get("source_groups")
    if source_groups is not None:
        source_groups = np.asarray(source_groups)
    else:
        source_groups = pd.util.hash_pandas_object(X_src, index=False).to_numpy()

    run_instance_id = str(uuid.uuid4())
    run_dir = ROOT / "results" / "runs" / "gap_evidence" / f"{exp_id}_s{seed}" / run_instance_id
    run_dir.mkdir(parents=True, exist_ok=False)
    processed_dir = run_dir / "processed"
    tag = f"{exp_id}_{src}"

    pipe, s_train, s_cal, s_sel, s_fval = build_source_four_way(
        X_src, y_src, num_cols, cat_cols,
        seed=seed,
        train_size=0.6, cal_size=0.1, sel_size=0.1,
        groups=source_groups,
        save_dir=processed_dir,
        tag=tag,
    )

    splits = {"train": s_train, "calibration": s_cal, "selection": s_sel,
              "final_validation": s_fval}
    split_indices, identity = inspect_split_bundle(
        processed_dir, tag, seed, X_src, y_src, splits
    )
    group_sets = {
        role: set(np.asarray(source_groups[index]).tolist())
        for role, index in split_indices.items()
    }
    source_groups_disjoint = all(
        group_sets[left].isdisjoint(group_sets[right])
        for left, right in (
            ("train", "calibration"), ("train", "selection"),
            ("train", "final_validation"), ("calibration", "selection"),
            ("calibration", "final_validation"), ("selection", "final_validation"),
        )
    )
    if not source_groups_disjoint:
        raise RuntimeError("Source group leakage detected across four-way partitions.")
    manifest = split_manifest(
        tag, seed, splits,
        groups={name: source_groups[idx] for name, idx in split_indices.items()},
    )
    manifest["bundle"] = identity
    split_path = processed_dir / f"{tag}_s{seed}_4way_split_manifest.json"
    save_json(manifest, split_path)

    # Persist and check the effective estimator before any classifier fitting.
    run_path = run_dir / "run.json"
    save_json({"model_parameters": rf.get_params(), "seed": seed,
               "run_instance_id": run_instance_id, "experiment": exp_id}, run_path)
    verify_forest(rf, model_cfg, seed, run_path)
    require_source(s_train, "forest_training")
    model_start = time.perf_counter()
    rf.fit(s_train.X, s_train.y)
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
    sel_metrics = classification_metrics(s_sel.y, p_sel, thr=threshold)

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
    run_metadata = {
        "experiment": exp_id,
        "run_instance_id": run_instance_id,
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
        "archive_metadata": archive_metadata,
        "archive_integrity": _run_metadata(exp_cfg, ds_cfg)["archive_integrity"],
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "git_commit": git_commit_hash(),
    }
    run_metadata = json_value(run_metadata)
    system.save_bundle(run_dir / "model", metadata=run_metadata)
    save_json(run_metadata, run_path)
    verify_forest(rf, model_cfg, seed, run_path)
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

    from src.attacks.attack_checkpoint import hash_features, hash_model
    experiment_manifest = create_manifest(
        experiment=exp_id,
        seed=seed,
        source=src,
        target=tgt,
        model_hash=hash_model(run_dir / "model" / "rf.joblib"),
        feature_hash=hash_features(
            list(X_src.columns),
            ROOT / "configs" / "feature_mapping.yaml",
        ),
        archive_hashes=archive_metadata,
        attack_config=run_cfg.get("attacks", {}),
        xai_config=run_cfg.get("xai", {}),
        risk_config=system.cfg.__dict__,
        source_split_manifest=manifest,
        run_config={
            "experiment_config": run_cfg,
            "dataset_config": ds_cfg,
            "model_config": model_cfg,
            "mapping": mapping,
            "constraints": load_yaml(ROOT / "configs" / "constraints.yaml"),
            "sampling_seed": sample_seed,
            "synthetic_rows": synthetic_rows if synthetic else None,
            "requested_gaps": sorted(gaps),
            "policy": system.cfg.__dict__,
            "split": identity,
            "model_parameters": rf.get_params(),
            "feature_order": list(X_src.columns),
            "threshold": threshold,
            "selected_threshold": float(threshold),
            "source_selection_fpr": float(sel_metrics["fpr"]),
            "source_validation_fpr": float(fval_metrics["fpr"]),
            "risk_weights": list(risk_weights),
            "risk_threshold": float(risk_fit["tau"]),
        },
    )
    experiment_manifest.update({
        "run_id": run_instance_id,
        "run_directory": run_dir.relative_to(ROOT).as_posix(),
        "data_mode": "synthetic" if synthetic else "real",
        "archive_integrity_status": {
            key: row.get("integrity_check") for key, row in archive_metadata.items()
        },
    })
    manifest_errors = validate_manifest(experiment_manifest)
    if manifest_errors:
        raise RuntimeError("Experiment manifest invalid: " + "; ".join(manifest_errors))
    update_status(experiment_manifest, "running")
    save_manifest(experiment_manifest)
    if active_manifests is not None:
        active_manifests.append(experiment_manifest)

    # Source model/risk configuration is frozen; only now read target rows.
    X_tgt, y_tgt, cats_tgt = _load_cached_dataset(
        tgt,
        run_cfg,
        ds_cfg,
        mapping,
        pair_features,
        archive_members,
        synthetic,
        synthetic_rows,
        sample_seed,
    )

    lineage = {k: experiment_manifest[k] for k in (
        "run_id", "model_hash", "feature_mapping_hash", "data_mode"
    )}
    lineage.update(source_cohort_sha256=identity["cohort_sha256"],
                   target_cohort_sha256=sample_digest(X_tgt, y_tgt))
    # Preserve the ordered, untransformed numeric inputs for independent replay.
    # No target rows enter model selection or fitting.
    if not synthetic:
        inputs_path = run_dir / "evaluation_inputs.npz"
        np.savez_compressed(inputs_path, columns=np.asarray(list(X_src.columns)),
                            source=X_src.to_numpy(), source_labels=y_src,
                            target=X_tgt.to_numpy(), target_labels=y_tgt)
        register_output(experiment_manifest, "evaluation_inputs", inputs_path, run_dir=run_dir)
    bundle["lineage"] = lineage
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
    res["main_row"].update(lineage)
    control = {
        **lineage, "experiment": f"WITHIN_{exp_id}", "source": src, "target": src,
        "seed": seed, "partition": s_fval.role, "decision_threshold": threshold,
        "feature_count": len(X_src.columns), "features": list(X_src.columns),
        "target_rows": len(s_fval.y), "target_cohort_sha256": sample_digest(s_fval.raw, s_fval.y),
        **fval_metrics, **fval_selective_metrics,
    }
    res["within_row"] = control
    if not synthetic:
        res["feature_compatibility"], res["domain_shift_report"] = feature_reports(
            X_src, X_tgt, experiment_manifest, mapping
        )
    for key, rows in res.items():
        if not isinstance(rows, list):
            continue
        for row in rows:
            if any(k in row and row[k] != v for k, v in lineage.items()):
                raise ValueError(f"Run identity mismatch in {key}")
            row.update(lineage)
            if key == "risk_rows":
                row["source_groups_disjoint"] = source_groups_disjoint

    masks_path = run_dir / "acceptance_masks.npz"
    np.savez_compressed(masks_path, **res["acceptance_masks"])
    register_output(experiment_manifest, "acceptance_masks", masks_path, run_dir=run_dir)
    if res["xai_rel_rows"]:
        check_shap_lineage(pd.DataFrame(res["xai_rel_rows"]), pd.DataFrame(res["xai_pair_rows"]))

    # --- Gap 7: leakage audit (fail hard on violation) ---
    audit_path = ROOT / "results" / "reports" / f"{exp_id}_s{seed}_leakage_audit.json"
    passed = leakage_report(audit_path)
    if not passed:
        raise RuntimeError(
            f"LEAKAGE AUDIT FAILED: {exp_id} seed={seed}. "
            f"See {audit_path} for violations."
        )
    leakage_audit_sha256 = hashlib.sha256(audit_path.read_bytes()).hexdigest()
    for key in ("risk_rows", "selective_rows", "robustness_quality_rows",
                "xai_rel_rows", "xai_pair_rows", "xai_lat_rows",
                "xai_latency_flow_rows"):
        for row in res.get(key, []):
            row["leakage_passed"] = True
            row["leakage_audit_sha256"] = leakage_audit_sha256

    freeze_tables(experiment_manifest, run_dir, res, gaps)
    freeze_output(experiment_manifest, run_dir, "leakage_audit", audit_path)
    if cats_tgt is not None:
        freeze_output(experiment_manifest, run_dir, "target_predictions",
                      ROOT / "results" / "predictions" / f"{exp_id}_s{seed}.csv")
    for name, meta in identity["files"].items():
        register_output(experiment_manifest, f"partition_{name}",
                        processed_dir / meta["filename"], run_dir=run_dir)
    for key, path in (
        ("split_manifest", split_path),
        ("model_preprocessor", run_dir / "model" / "preprocessor.joblib"),
        ("model_domain", run_dir / "model" / "domain_ref.joblib"),
        ("model_risk", run_dir / "model" / "risk_config.json"),
        ("model_rf", run_dir / "model" / "rf.joblib"),
        ("model_calibrator", run_dir / "model" / "calibrator.joblib"),
        ("source_predictions", run_dir / "source_predictions.csv"),
        ("run_metadata", run_dir / "run.json"),
    ):
        register_output(experiment_manifest, key, path, run_dir=run_dir)
    save_manifest(experiment_manifest)

    return {
        "ablation_rows": res["ablation_rows"],
        "risk_rows": res["risk_rows"],
        "selective_rows": res["selective_rows"],
        "attack_rows": res["attack_rows"],
        "attack_flow_rows": res["attack_flow_rows"],
        "robustness_quality_rows": res["robustness_quality_rows"],
        "xai_rel_rows": res["xai_rel_rows"],
        "xai_pair_rows": res["xai_pair_rows"],
        "xai_lat_rows": res["xai_lat_rows"],
        "xai_latency_flow_rows": res["xai_latency_flow_rows"],
        "main_row": res["main_row"],
        "within_row": control,
        "feature_compatibility": res.get("feature_compatibility", []),
        "domain_shift_report": res.get("domain_shift_report", []),
        "manifest": manifest,
        "experiment_manifest": experiment_manifest,
        "leakage_passed": passed,
    }


def publish_explanations(all_xai_rel, all_xai_pairs, all_xai_lat, all_xai_lat_flows, gaps):
    """Publish verified per-run explanation records and regenerate aggregate plots."""
    # --- Write Gap 5 evidence ---
    if all_xai_rel and gaps & {5, 6}:
        rel_path = ROOT / "results" / "tables" / "shap_reliability.csv"
        # Validate incoming and combined views before publishing either file.
        check_shap_lineage(pd.DataFrame(all_xai_rel), pd.DataFrame(all_xai_pairs))
        rel_df = _combined_rows(rel_path, all_xai_rel, ["experiment", "seed", "condition"])
        pair_path = ROOT / "results" / "tables" / "shap_pair_manifest.csv"
        pairs = _combined_rows(pair_path, all_xai_pairs, ["experiment", "seed", "condition", "pair_id"])
        check_shap_lineage(rel_df, pairs)
        # The release is a condition registry. Keep unmeasured conditions
        # visible with zero pairs, no metric values and an explicit reason.
        from src.explainability.shap_conditions import CONDITION_NAMES, MIN_PAIRS
        if "condition_status" in rel_df:
            rel_df = rel_df[rel_df.condition_status != "not_run"].copy()
        unmeasured = []
        for _, cohort in rel_df.groupby(["experiment", "seed"]):
            identity = cohort.iloc[0]
            for condition in sorted(set(CONDITION_NAMES) - set(cohort.condition)):
                row = {key: identity[key] for key in (
                    "experiment", "seed", "source", "target", "data_mode", "run_id",
                    "model_hash", "shap_config_hash", "feature_mapping_hash",
                    "source_cohort_sha256", "target_cohort_sha256")}
                unmeasured.append(dict(row, condition=condition, condition_status="not_run",
                                       n_samples=0, n_matched_pairs=0))
        registry = pd.concat([rel_df, pd.DataFrame(unmeasured)], ignore_index=True)
        check_shap_lineage(registry, pairs)
        registry.to_csv(rel_path, index=False)
        pairs.to_csv(pair_path, index=False)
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
            n_seeds=("seed", "nunique"),
            mean_stability_cosine=("stability_cosine", "mean"),
            std_stability_cosine=("stability_cosine", "std"),
            mean_stability_overlap=("stability_overlap", "mean"),
            std_stability_overlap=("stability_overlap", "std"),
            mean_stability_spearman=("stability_spearman", "mean"),
            std_stability_spearman=("stability_spearman", "std"),
            mean_consistency_cosine=("consistency_cosine", "mean"),
            std_consistency_cosine=("consistency_cosine", "std"),
            mean_fidelity_gap=("fidelity_gap", "mean"),
            std_fidelity_gap=("fidelity_gap", "std"),
            mean_matched_pairs=("n_matched_pairs", "mean"),
        ).reset_index()
        summary.to_csv(
            ROOT / "results" / "tables" / "shap_reliability_summary.csv", index=False
        )
        pair_count_keys = ["experiment", "seed", "condition"]
        pair_count_keys.extend(
            key for key in (
                "run_id", "model_hash", "feature_mapping_hash", "data_mode",
                "leakage_passed", "leakage_audit_sha256",
            ) if key in registry.columns
        )
        pair_counts = registry.groupby(pair_count_keys, as_index=False).agg(
            n_samples=("n_samples", "sum"),
            matched_pairs=("n_matched_pairs", "sum"),
            invalid_pair_count=("invalid_pair_count", "sum"),
        )
        if "original_sample_id" not in pairs:
            raise ValueError(
                "SHAP pair manifest is missing original_sample_id for independent-pair counts."
            )
        independent_pairs = pairs.groupby(
            ["experiment", "seed", "condition"], as_index=False
        ).agg(independent_pairs=("original_sample_id", "nunique"))
        pair_counts = pair_counts.merge(
            independent_pairs,
            on=["experiment", "seed", "condition"],
            how="left",
            validate="one_to_one",
        )
        pair_counts["independent_pairs"] = pair_counts["independent_pairs"].fillna(0).astype(int)
        pair_counts["condition_status"] = np.select(
            [pair_counts["n_samples"].eq(0), pair_counts["independent_pairs"].ge(MIN_PAIRS)],
            ["not_run", "complete"], default="insufficient_samples")
        pair_counts.to_csv(
            ROOT / "results" / "tables" / "shap_pair_counts.csv", index=False
        )
        required_conditions = {"clean_source", "small_noise", "cross_benchmark", "valid_adversarial"}
        missing_rows = []
        for exp in SUPPORTED_EXPERIMENTS:
            for seed in (11, 22, 42):
                present = set(rel_df[
                    (rel_df["experiment"] == exp) & (rel_df["seed"] == seed)
                ]["condition"])
                for condition in sorted(required_conditions - present):
                    missing_rows.append({
                        "experiment": exp,
                        "seed": seed,
                        "missing_condition": condition,
                        "matched_pairs": 0, "required_pairs": MIN_PAIRS,
                    })
                rows = rel_df[
                    (rel_df["experiment"] == exp) & (rel_df["seed"] == seed)
                ]
                for _, row in rows.iterrows():
                    if (
                        row.get("condition_status") != "complete"
                        or int(row.get("n_matched_pairs", 0)) < MIN_PAIRS
                    ):
                        missing_rows.append({
                            "experiment": exp,
                            "seed": seed,
                            "missing_condition": row["condition"],
                            "matched_pairs": int(row.get("n_matched_pairs", 0)),
                            "required_pairs": MIN_PAIRS,
                        })
        pd.DataFrame(missing_rows, columns=[
            "experiment", "seed", "missing_condition", "matched_pairs", "required_pairs"
        ]).to_csv(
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
            raise RuntimeError("Latency plot generation failed") from e
        # Per-seed summary
        lat_summary = lat_df.groupby(["experiment", "strategy"]).agg(
            n_seeds=("seed", "nunique"),
            mean_shap_time_s=("shap_time_s", "mean"),
            std_shap_time_s=("shap_time_s", "std"),
            mean_latency_ms=("total_latency_ms_per_flow", "mean"),
            std_latency_ms=("total_latency_ms_per_flow", "std"),
            mean_latency_p50_ms=("latency_p50_ms", "mean"),
            std_latency_p50_ms=("latency_p50_ms", "std"),
            mean_latency_p95_ms=("latency_p95_ms", "mean"),
            std_latency_p95_ms=("latency_p95_ms", "std"),
            mean_latency_p99_ms=("latency_p99_ms", "mean"),
            std_latency_p99_ms=("latency_p99_ms", "std"),
            mean_pct_explained=("pct_explained", "mean"),
            std_pct_explained=("pct_explained", "std"),
            mean_peak_memory_mb=("peak_mem_mb", "mean"),
            std_peak_memory_mb=("peak_mem_mb", "std"),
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
        flow_path = ROOT / "results" / "tables" / "xai_latency_flows.csv"
        _merge_table(
            flow_path,
            all_xai_lat_flows,
            ["experiment", "seed", "explanation_method", "sample_id"],
        )
        try:
            plot_xai_capture(
                capture,
                str(ROOT / "results" / "graphs" / "xai_capture_vs_budget.png"),
            )
        except Exception as e:
            raise RuntimeError(f"XAI capture plot generation failed: {e}") from e
        print(f"Gap 6: {len(all_xai_lat)} XAI latency rows -> {lat_path}")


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

    active = []
    try:
        _execute(args, active)
    except BaseException as exc:
        for item in active:
            if item["status"] == "running":
                update_status(item, "incomplete")
                item["failure"] = str(exc)
                save_manifest(item)
        raise


def _execute(args, run_manifests):
    gaps = set(args.gaps)
    if not set(args.seeds) <= set(FROZEN_SEEDS):
        raise SystemExit(f"Only frozen seeds are allowed: {FROZEN_SEEDS}")
    if len(args.seeds) != len(set(args.seeds)):
        raise SystemExit("Each frozen seed may be run only once per command.")

    exp_cfg = load_yaml(ROOT / "configs" / "experiment_config.yaml")
    ds_cfg = load_yaml(ROOT / "configs" / "dataset_config.yaml")
    model_cfg = load_yaml(ROOT / "configs" / "model_config.yaml")
    mapping = load_mapping(str(ROOT / "configs" / "feature_mapping.yaml"))
    if len(set(args.experiments)) != len(args.experiments):
        raise ValueError("Duplicate experiment in one release")
    for seed in args.seeds:
        configured_forest(model_cfg, seed)  # validate before writing shared outputs

    for d in ("results/tables", "results/graphs", "results/reports",
              "results/processed", "results/runs"):
        ensure_dir(ROOT / d)

    # Record run metadata
    meta = _run_metadata(exp_cfg, ds_cfg)
    meta.update(experiments=args.experiments, seeds=args.seeds, gaps=sorted(gaps),
                data_mode="synthetic" if args.synthetic else "real")
    save_json(meta, ROOT / "results" / "runs" / "gap_evidence_meta.json")

    # Warn about blocked experiments
    for blocked in BLOCKED_EXPERIMENTS:
        if blocked in (args.experiments or []):
            print(f"WARNING: {blocked} is blocked (ToN-IoT archive truncated). Skipping.")

    reports = {"feature_compatibility": [], "domain_shift_report": []}
    all_ablations, all_risk_rows, all_selective, all_attacks, all_attack_flows = [], [], [], [], []
    all_robustness_quality = []
    all_xai_rel, all_xai_pairs, all_xai_lat, all_xai_lat_flows, all_main = [], [], [], [], []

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
                    active_manifests=run_manifests,
                )
                elapsed = time.perf_counter() - t0
                all_ablations.extend(result["ablation_rows"])
                all_risk_rows.extend(result["risk_rows"])
                all_selective.extend(result["selective_rows"])
                all_attacks.extend(result["attack_rows"])
                all_attack_flows.extend(result["attack_flow_rows"])
                all_robustness_quality.extend(result["robustness_quality_rows"])
                all_xai_rel.extend(result["xai_rel_rows"])
                all_xai_pairs.extend(result["xai_pair_rows"])
                all_xai_lat.extend(result["xai_lat_rows"])
                all_xai_lat_flows.extend(result["xai_latency_flow_rows"])
                all_main.extend((result["main_row"], result["within_row"]))
                for name in reports:
                    reports[name].extend(result[name])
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

    for name, rows in reports.items():
        if rows:
            _merge_table(ROOT / "results" / "tables" / f"{name}.csv", rows,
                         ["experiment", "seed", "feature"])

    # --- Write Gap 2 evidence ---
    if all_ablations and 2 in gaps:
        abl_path = ROOT / "results" / "tables" / "ablation_results.csv"
        _merge_table(
            abl_path,
            all_ablations,
            ["experiment", "seed", "ablation", "mode", "target_coverage"],
        )
        print(f"\nGap 2: {len(all_ablations)} ablation rows -> {abl_path}")
        risk_path = ROOT / "results" / "tables" / "risk_evidence.csv"
        _merge_table(
            risk_path,
            all_risk_rows,
            ["experiment", "seed", "method"],
        )
        print(f"Gap 2: {len(all_risk_rows)} risk rows -> {risk_path}")

    # --- Write Gap 3 evidence ---
    if all_selective and 3 in gaps:
        sel_path = ROOT / "results" / "tables" / "selective_results.csv"
        _merge_table(
            sel_path,
            all_selective,
            ["experiment", "seed", "method", "target_coverage"],
        )
        print(f"Gap 3: {len(all_selective)} selective rows -> {sel_path}")

    # --- Write Gap 4 evidence ---
    if all_robustness_quality and ({4, 5} & gaps):
        _merge_table(
            ROOT / "results" / "tables" / "robustness_quality.csv",
            all_robustness_quality,
            ["experiment", "seed", "condition"],
        )
    if all_attacks and ({4, 5} & gaps):
        atk_path = ROOT / "results" / "tables" / "attack_results.csv"
        all_attacks_df = _merge_table(
            atk_path,
            all_attacks,
            ["experiment", "seed", "attack_type", "budget"],
        )
        _merge_table(
            ROOT / "results" / "tables" / "attack_flow_results.csv",
            all_attack_flows,
            ["experiment", "seed", "attack_type", "budget", "target_row_index"],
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
        seed_summary = all_attacks_df.groupby(
            ["experiment", "attack_type", "budget"], as_index=False
        ).agg(
            n_seeds=("seed", "nunique"),
            evasion_rate_mean=("evasion_rate_valid", "mean"),
            evasion_rate_sd=("evasion_rate_valid", "std"),
            inspect_rate_mean=("inspect_rate", "mean"),
            inspect_rate_sd=("inspect_rate", "std"),
            valid_perturbation_rate_mean=("valid_perturbation_rate", "mean"),
            valid_perturbation_rate_sd=("valid_perturbation_rate", "std"),
            mean_queries=("mean_queries", "mean"),
            mean_queries_sd=("mean_queries", "std"),
        )
        seed_summary.to_csv(
            ROOT / "results" / "tables" / "attack_seed_summary.csv", index=False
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
            raise RuntimeError("Evidence plot generation failed") from e
        print(f"Gap 4: {len(all_attacks)} attack rows -> {atk_path}")

    publish_explanations(all_xai_rel, all_xai_pairs, all_xai_lat, all_xai_lat_flows, gaps)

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

    for saved_manifest in run_manifests:
        exp_id = saved_manifest["experiment"]
        seed = saved_manifest["seed"]
        stage_outputs = []
        if {4, 5} & gaps:
            expected_samples = 20 if args.synthetic else 200
            checkpoint_dir = (
                ROOT / "results" / "checkpoints" / exp_id / f"seed_{seed}"
            )
            for atype in ("transfer", "score", "label"):
                for budget in (25, 50, 100, 250):
                    checkpoint_path = checkpoint_dir / f"{atype}_Q{budget}.json"
                    if not checkpoint_path.exists():
                        raise RuntimeError(
                            f"Missing completed attack checkpoint: {checkpoint_path}"
                        )
                    checkpoint = json.loads(
                        checkpoint_path.read_text(encoding="utf-8")
                    )
                    if (
                        checkpoint.get("status") != "completed"
                        or checkpoint.get("completed_samples") != expected_samples
                    ):
                        raise RuntimeError(
                            f"Attack checkpoint is incomplete: {checkpoint_path}"
                        )
                    stage_outputs.append(
                        (f"attack_{atype}_Q{budget}", checkpoint_path)
                    )
            stage_outputs.extend([
                ("attack_results", ROOT / "results" / "tables" / "attack_results.csv"),
                ("attack_flow_results", ROOT / "results" / "tables" / "attack_flow_results.csv"),
                ("attack_validity", ROOT / "results" / "tables" / "attack_validity.csv"),
                ("attack_summary", ROOT / "results" / "tables" / "attack_summary.csv"),
                ("attack_seed_summary", ROOT / "results" / "tables" / "attack_seed_summary.csv"),
                ("attack_plot", ROOT / "results" / "graphs" / "attack_vs_budget.png"),
            ])
        if 5 in gaps:
            stage_outputs.extend([
                ("shap_reliability", ROOT / "results" / "tables" / "shap_reliability.csv"),
                ("shap_summary", ROOT / "results" / "tables" / "shap_reliability_summary.csv"),
                ("shap_pairs", ROOT / "results" / "tables" / "shap_pair_manifest.csv"),
                ("shap_pair_counts", ROOT / "results" / "tables" / "shap_pair_counts.csv"),
                ("shap_missing", ROOT / "results" / "tables" / "shap_missing_conditions.csv"),
                ("shap_plot", ROOT / "results" / "graphs" / "shap_reliability.png"),
            ])
        if 6 in gaps:
            stage_outputs.extend([
                ("xai_latency", ROOT / "results" / "tables" / "xai_latency.csv"),
                ("xai_latency_flows", ROOT / "results" / "tables" / "xai_latency_flows.csv"),
                ("xai_latency_summary", ROOT / "results" / "tables" / "xai_latency_summary.csv"),
                ("xai_capture", ROOT / "results" / "tables" / "xai_capture.csv"),
                ("xai_latency_plot", ROOT / "results" / "graphs" / "xai_latency.png"),
            ])
        run_dir = ROOT / saved_manifest["run_directory"]
        for key, path in stage_outputs:
            freeze_output(saved_manifest, run_dir, key, path)
        required = {"within_results", "acceptance_masks", "main_results", "run_metadata", "model_rf", "model_calibrator",
                    "source_predictions", "split_manifest", "leakage_audit"}
        if not args.synthetic:
            required.update({"feature_compatibility", "domain_shift_report", "target_predictions"})
        required.update(key for key, _ in stage_outputs)
        if 2 in gaps:
            required.add("ablation_results")
        if 3 in gaps:
            required.add("selective_results")
        complete_run(saved_manifest, ROOT, required)

    save_json(meta, ROOT / "results" / "runs" / "last_run_meta.json")

    # --- Blocked experiment notice ---
    print("\n--- Blocked experiments (ToN-IoT archive truncated) ---")
    for b in sorted(BLOCKED_EXPERIMENTS):
        print(f"  {b}: BLOCKED — replace and verify ToN-IoT archive before running")

    print("\nDone. Run scripts/check_outputs.py to verify all required artifacts exist.")


if __name__ == "__main__":
    main()
