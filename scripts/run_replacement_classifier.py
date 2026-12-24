"""Source-only replacement-classifier comparison for the six E1-E6 directions."""

import argparse
import hashlib
import importlib.metadata
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.run_phase3_initial_models import _metric_row, _write_csv, _write_json  # noqa: E402
from scripts.run_pair import load_harmonised_data  # noqa: E402
from src.data.feature_mapping import (  # noqa: E402
    harmonised_feature_columns,
    load_mapping,
    resolve_common_features,
)
from src.data.preprocessing import (  # noqa: E402
    build_source_four_way,
    inspect_split_bundle,
    split_manifest,
)
from src.models.calibration import ProbCalibrator  # noqa: E402
from src.utils.io import git_commit_hash, load_yaml  # noqa: E402
from src.utils.leakage import (  # noqa: E402
    DataSplit,
    audit,
    leakage_report,
    reset_audit,
    require_source,
)

SEEDS = (11, 22, 42)
FPR_CAPS = (0.05, 0.10)
MODEL_FAMILIES = ("LogisticRegression", "ExtraTrees", "HistGradientBoosting")
CLASS_WEIGHT_CANDIDATES = ("unweighted", "balanced")
CALIBRATION_METHODS = ("isotonic", "platt")
PRIMARY_SELECTION_CAP = 0.10

DIRECTIONS = {
    "E1": ("cic", "unsw_test", "unsw"),
    "E2": ("cic", "ton", "ton"),
    "E3": ("unsw_train", "cic", "cic"),
    "E4": ("unsw_train", "ton", "ton"),
    "E5": ("ton", "cic", "cic"),
    "E6": ("ton", "unsw_test", "unsw"),
}
SOURCE_SPECS = {
    "cic": ("cic", "cic", "E1_cic"),
    "unsw": ("unsw_train", "unsw", "E3_unsw"),
    "ton": ("ton", "ton", "E5_ton"),
}


def _digest_strings(values: np.ndarray) -> str:
    digest = hashlib.sha256()
    for value in np.asarray(values, dtype=str):
        digest.update(value.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def _cohort_digest(X: pd.DataFrame, y: np.ndarray, sample_ids: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(pd.util.hash_pandas_object(X, index=False).to_numpy().tobytes())
    digest.update(np.asarray(y, dtype=np.int64).tobytes())
    digest.update(_digest_strings(sample_ids).encode("ascii"))
    return digest.hexdigest()


def _load_role(
    role: str,
    dataset_key: str,
    archive_members: list[str] | None,
    features: list[str],
    dataset_config: dict,
    experiment_config: dict,
    mapping: dict,
    seed: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    loaded = load_harmonised_data(
        [role],
        experiment_config,
        dataset_config,
        mapping,
        seed=seed,
        feature_set="legacy",
        features_by_dataset={role: features},
        archive_members_by_dataset=(
            {role: archive_members} if archive_members is not None else {}
        ),
        dataset_aliases={role: dataset_key},
        include_source_row=True,
        write_sampling_report=False,
    )[role]
    X, y, _ = loaded
    columns = harmonised_feature_columns(features, "legacy")
    attrs = dict(X.attrs)
    X = X.loc[:, columns].copy()
    X.attrs.update(attrs)
    X.attrs["source_groups"] = pd.util.hash_pandas_object(
        X, index=False
    ).to_numpy(dtype=np.uint64)
    sample_ids = X.attrs.get("source_sample_ids")
    if sample_ids is None or len(sample_ids) != len(X):
        raise RuntimeError(f"Original archive row identifiers are missing for {role}.")
    y = np.asarray(y, dtype=np.int64)
    if len(y) != len(X) or set(np.unique(y)) != {0, 1}:
        raise ValueError(f"{role} must contain both binary classes and aligned rows.")
    if np.isinf(X.to_numpy(dtype=float)).any():
        raise ValueError(f"{role} contains infinite harmonized feature values.")
    return X, y


def _new_classifier(family: str, weight: str, seed: int):
    class_weight = None if weight == "unweighted" else "balanced"
    if family == "LogisticRegression":
        return LogisticRegression(
            max_iter=1000,
            class_weight=class_weight,
            random_state=int(seed),
        )
    if family == "ExtraTrees":
        return ExtraTreesClassifier(
            n_estimators=200,
            max_depth=None,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight=class_weight,
            n_jobs=1,
            random_state=int(seed),
        )
    if family == "HistGradientBoosting":
        return HistGradientBoostingClassifier(
            learning_rate=0.1,
            max_iter=200,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=1.0,
            early_stopping=False,
            class_weight=class_weight,
            random_state=int(seed),
        )
    raise ValueError(f"Unsupported classifier family: {family}")


def _threshold_for_fpr(
    y_true: np.ndarray, probabilities: np.ndarray, fpr_cap: float
) -> tuple[float, dict]:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probabilities, dtype=float)
    if not 0.0 <= fpr_cap <= 1.0:
        raise ValueError(f"Invalid FPR cap: {fpr_cap}")
    if len(y) != len(p) or set(np.unique(y)) != {0, 1} or not np.isfinite(p).all():
        raise ValueError("Threshold selection requires aligned finite scores and both classes.")

    fpr, tpr, thresholds = roc_curve(y, p, drop_intermediate=False)
    eligible = np.flatnonzero(fpr <= fpr_cap)
    if not len(eligible):
        raise RuntimeError(f"No empirical ROC threshold satisfies FPR cap {fpr_cap}.")
    positive = int((y == 1).sum())
    negative = int((y == 0).sum())

    def rank(index: int) -> tuple:
        tp = tpr[index] * positive
        fp = fpr[index] * negative
        fn = positive - tp
        tn = negative - fp
        attack_precision = tp / max(tp + fp, 1.0)
        benign_precision = tn / max(tn + fn, 1.0)
        attack_f1 = 2 * attack_precision * tpr[index] / max(
            attack_precision + tpr[index], 1e-12
        )
        benign_recall = 1.0 - fpr[index]
        benign_f1 = 2 * benign_precision * benign_recall / max(
            benign_precision + benign_recall, 1e-12
        )
        macro_f1 = (attack_f1 + benign_f1) / 2.0
        threshold = float(thresholds[index])
        distance = abs(threshold - 0.5) if np.isfinite(threshold) else float("inf")
        return (
            float(tpr[index]),
            float(macro_f1),
            -float(fpr[index]),
            -distance,
            threshold,
        )

    best_index = max(eligible.tolist(), key=rank)
    threshold = float(thresholds[best_index])
    if not np.isfinite(threshold):
        threshold = float(np.nextafter(np.max(p), np.inf))
    metrics, _ = _metric_row(y, p, threshold)
    metrics["balanced_accuracy"] = (
        float(metrics["benign_recall"]) + float(metrics["attack_recall"])
    ) / 2.0
    metrics["fpr_cap"] = float(fpr_cap)
    metrics["fpr_cap_met"] = bool(metrics["fpr"] <= fpr_cap)
    return threshold, metrics


def _select_candidate(rows: list[dict]) -> dict:
    eligible = [
        row
        for row in rows
        if np.isclose(float(row["fpr_cap"]), PRIMARY_SELECTION_CAP)
        and bool(row["fpr_cap_met"])
    ]
    if not eligible:
        raise RuntimeError("No source candidate has a valid 10% FPR operating point.")
    return sorted(
        eligible,
        key=lambda row: (
            -float(row["attack_recall"]),
            -float(row["balanced_accuracy"]),
            -float(row["macro_f1"]),
            float(row["fpr"]),
            str(row.get("model_family", row.get("candidate_id", ""))),
            str(row.get("class_weight", "")),
            str(row.get("calibration_method", "")),
        ),
    )[0]


def _target_metric_rows(
    experiment: str,
    seed: int,
    selected: dict,
    target_split: DataSplit,
    calibrated_probabilities: np.ndarray,
    thresholds: dict[str, float],
    cohort_digest: str,
) -> tuple[list[dict], pd.DataFrame]:
    rows = []
    predictions = pd.DataFrame(
        {
            "sample_id": np.asarray(
                target_split.raw.attrs["source_sample_ids"], dtype=str
            ),
            "actual_label": target_split.y,
            "calibrated_attack_probability": calibrated_probabilities,
        }
    )
    for cap in FPR_CAPS:
        key = f"{int(cap * 100)}"
        threshold = thresholds[key]
        metrics, _ = _metric_row(
            target_split.y, calibrated_probabilities, threshold
        )
        metrics.update(
            {
                "experiment": experiment,
                "seed": int(seed),
                "source_dataset": selected["source_dataset"],
                "model_family": selected["model_family"],
                "class_weight": selected["class_weight"],
                "calibration_method": selected["calibration_method"],
                "source_fpr_cap": cap,
                "source_selected_threshold": threshold,
                "source_fpr_cap_met": bool(
                    selected[f"source_fpr_cap_{key}_met"]
                ),
                "target_cohort_sha256": cohort_digest,
                "target_labels_used_for_selection": False,
            }
        )
        metrics["balanced_accuracy"] = (
            float(metrics["benign_recall"]) + float(metrics["attack_recall"])
        ) / 2.0
        metrics["target_fpr_cap_met"] = bool(metrics["fpr"] <= cap)
        metrics["class_collapse"] = bool(
            metrics["tp"] + metrics["fp"] == 0
            or metrics["tn"] + metrics["fn"] == 0
        )
        rows.append(metrics)
        predictions[f"predicted_label_fpr_{key}"] = (
            calibrated_probabilities >= threshold
        ).astype(np.int64)
        predictions[f"threshold_fpr_{key}"] = threshold
    return rows, predictions


def run(
    seeds: tuple[int, ...] = SEEDS,
    max_rows_per_dataset: int | None = None,
    output_dir: str | Path | None = None,
) -> dict:
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Seeds must be a non-empty sequence of unique integers.")
    if not set(seeds).issubset(SEEDS):
        raise ValueError(f"Only the frozen seeds {SEEDS} are supported.")

    dataset_config = load_yaml(ROOT / "configs" / "dataset_config.yaml")
    experiment_config = load_yaml(ROOT / "configs" / "experiment_config.yaml")
    mapping = load_mapping(str(ROOT / "configs" / "feature_mapping.yaml"))
    if max_rows_per_dataset is not None:
        if max_rows_per_dataset < 1:
            raise ValueError("max_rows_per_dataset must be positive.")
        experiment_config["max_rows_per_dataset"] = int(max_rows_per_dataset)
    verified = set(experiment_config.get("verified_datasets", []))
    if "ton_processed_network" not in verified:
        raise RuntimeError("The CRC-verified processed-network ToN cohort is not approved.")
    if "ton_raw" not in set(experiment_config.get("blocked_datasets", [])):
        raise RuntimeError("The truncated raw ToN-IoT archive must remain blocked.")

    from scripts.run_gap_evidence import _recorded_archives

    archive_records = {}
    for source_key, _, target_key in DIRECTIONS.values():
        source_dataset = "unsw" if source_key == "unsw_train" else source_key
        target_dataset = target_key
        pair = tuple(dict.fromkeys((source_dataset, target_dataset)))
        archive_records.update(_recorded_archives(dataset_config, pair, synthetic=False))

    if output_dir is None:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output_path = ROOT / "results" / "replacement_classifier" / run_id
    else:
        output_path = Path(output_dir)
        if not output_path.is_absolute():
            output_path = ROOT / output_path
    output_path.mkdir(parents=True, exist_ok=False)
    for name in (
        "metrics",
        "models",
        "split_manifests",
        "leakage_audits",
        "predictions",
    ):
        (output_path / name).mkdir(parents=True, exist_ok=True)

    source_data_cache: dict[tuple[str, int], tuple[pd.DataFrame, np.ndarray]] = {}
    source_results: dict[tuple[str, int], dict] = {}
    selection_rows = []
    final_validation_rows = []

    for source_dataset, (source_role, canonical_dataset, tag) in SOURCE_SPECS.items():
        source_pairs = {
            "cic": (["cic", "unsw"], ["cic", "ton"]),
            "unsw": (["cic", "unsw"], ["unsw", "ton"]),
            "ton": (["cic", "ton"], ["unsw", "ton"]),
        }[source_dataset]
        pair_features = [
            resolve_common_features(mapping, pair) for pair in source_pairs
        ]
        if pair_features[0] != pair_features[1]:
            raise RuntimeError(
                f"{source_dataset} cannot share a frozen model across directions "
                "because its pair-specific feature contracts differ."
            )
        source_features = pair_features[0]
        ds_info = dataset_config["datasets"][canonical_dataset]
        source_members = (
            ds_info.get("source_archive_members")
            if source_role == "unsw_train"
            else ds_info.get("archive_members")
        )

        for seed in seeds:
            _log(
                f"Loading source cohort {source_dataset}, seed {seed}.",
                output_path / "training.log",
            )
            X, y = _load_role(
                source_role,
                canonical_dataset,
                source_members,
                source_features,
                dataset_config,
                experiment_config,
                mapping,
                seed,
            )
            source_data_cache[(source_role, seed)] = (X, y)
            sample_ids = np.asarray(X.attrs["source_sample_ids"], dtype=str)
            groups = np.asarray(X.attrs["source_groups"], dtype=np.uint64)
            if len(groups) != len(y):
                raise RuntimeError("Source duplicate-group values are misaligned.")

            split_dir = output_path / "split_manifests" / tag / f"seed{seed}"
            split_dir.mkdir(parents=True, exist_ok=False)
            reset_audit()
            pipe, s_train, s_cal, s_sel, s_fval = build_source_four_way(
                X,
                y,
                list(X.columns),
                [],
                seed=seed,
                train_size=0.6,
                cal_size=0.1,
                sel_size=0.1,
                groups=groups,
                save_dir=split_dir,
                tag=tag,
            )
            splits = {
                "train": s_train,
                "calibration": s_cal,
                "selection": s_sel,
                "final_validation": s_fval,
            }
            indices, bundle = inspect_split_bundle(
                split_dir, tag, seed, X, y, splits
            )
            group_sets = {
                name: set(groups[index].tolist())
                for name, index in indices.items()
            }
            if any(
                not group_sets[left].isdisjoint(group_sets[right])
                for index, left in enumerate(group_sets)
                for right in list(group_sets)[index + 1 :]
            ):
                raise RuntimeError("Duplicate groups crossed source partitions.")
            split_groups = {
                name: groups[index] for name, index in indices.items()
            }
            manifest = split_manifest(tag, seed, splits, groups=split_groups)
            manifest["bundle"] = bundle
            manifest_path = split_dir / f"{tag}_s{seed}_4way_split_manifest.json"
            _write_json(manifest, manifest_path)
            role_names = {
                "train": "source_train",
                "calibration": "source_calibration",
                "selection": "source_selection",
                "final_validation": "source_final_validation",
            }
            sample_roles = np.empty(len(y), dtype=object)
            for role, part in indices.items():
                sample_roles[part] = role_names[role]
            _write_csv(
                pd.DataFrame(
                    {
                        "source_dataset": source_dataset,
                        "seed": int(seed),
                        "sample_id": sample_ids,
                        "duplicate_group_hash": groups.astype(str),
                        "label": y,
                        "role": sample_roles,
                    }
                ),
                split_dir / f"{tag}_seed{seed}_source_rows.csv",
            )

            candidate_by_key = {}
            source_selection_for_source = []
            for family in MODEL_FAMILIES:
                for weight in CLASS_WEIGHT_CANDIDATES:
                    classifier = _new_classifier(family, weight, seed)
                    require_source(s_train, "replacement_classifier_fit")
                    started = time.perf_counter()
                    classifier.fit(s_train.X, s_train.y)
                    fit_seconds = time.perf_counter() - started
                    p_cal_raw = classifier.predict_proba(s_cal.X)[:, 1]
                    p_sel_raw = classifier.predict_proba(s_sel.X)[:, 1]
                    for calibration_method in CALIBRATION_METHODS:
                        calibrator = ProbCalibrator(method=calibration_method).fit(
                            p_cal_raw, s_cal.y, s_cal
                        )
                        p_sel = calibrator.predict(p_sel_raw)
                        candidate = (
                            family,
                            weight,
                            calibration_method,
                        )
                        thresholds = {}
                        candidate_rows = {}
                        for cap in FPR_CAPS:
                            require_source(s_sel, "source_fpr_threshold_selection")
                            threshold, metrics = _threshold_for_fpr(
                                s_sel.y, p_sel, cap
                            )
                            cap_key = f"{int(cap * 100)}"
                            thresholds[cap_key] = threshold
                            metrics.update(
                                {
                                    "source_dataset": source_dataset,
                                    "seed": int(seed),
                                    "model_family": family,
                                    "class_weight": weight,
                                    "calibration_method": calibration_method,
                                    "candidate_id": (
                                        f"{family}_{weight}_{calibration_method}"
                                    ),
                                    "source_fpr_cap": cap,
                                    "model_fit_seconds": float(fit_seconds),
                                    "source_selection_rows": int(len(s_sel.y)),
                                }
                            )
                            selection_rows.append(metrics)
                            source_selection_for_source.append(metrics)
                            candidate_rows[cap_key] = metrics
                        candidate_by_key[candidate] = {
                            "classifier": classifier,
                            "calibrator": calibrator,
                            "thresholds": thresholds,
                            "selection_rows": candidate_rows,
                            "fit_seconds": fit_seconds,
                        }

            chosen_row = _select_candidate(source_selection_for_source)
            chosen_key = (
                chosen_row["model_family"],
                chosen_row["class_weight"],
                chosen_row["calibration_method"],
            )
            chosen = candidate_by_key[chosen_key]
            thresholds = chosen["thresholds"]
            p_fval_raw = chosen["classifier"].predict_proba(s_fval.X)[:, 1]
            p_fval = chosen["calibrator"].predict(p_fval_raw)
            audit("final_source_validation", s_fval)
            final_validation_by_cap = {}
            for cap in FPR_CAPS:
                cap_key = f"{int(cap * 100)}"
                threshold = thresholds[cap_key]
                metrics, _ = _metric_row(s_fval.y, p_fval, threshold)
                metrics.update(
                    {
                        "source_dataset": source_dataset,
                        "seed": int(seed),
                        "model_family": chosen_row["model_family"],
                        "class_weight": chosen_row["class_weight"],
                        "calibration_method": chosen_row["calibration_method"],
                        "source_fpr_cap": cap,
                        "source_selected_threshold": threshold,
                        "source_selection_fpr": chosen["selection_rows"][
                            cap_key
                        ]["fpr"],
                        "source_selection_attack_recall": chosen[
                            "selection_rows"
                        ][cap_key]["attack_recall"],
                    }
                )
                metrics["balanced_accuracy"] = (
                    float(metrics["benign_recall"])
                    + float(metrics["attack_recall"])
                ) / 2.0
                metrics["class_collapse"] = bool(
                    metrics["tp"] + metrics["fp"] == 0
                    or metrics["tn"] + metrics["fn"] == 0
                )
                final_validation_rows.append(metrics)
                final_validation_by_cap[cap_key] = metrics

            audit_path = (
                output_path
                / "leakage_audits"
                / f"{tag}_seed{seed}_source.json"
            )
            if not leakage_report(audit_path):
                raise RuntimeError(f"Source-only leakage audit failed for {tag}/seed{seed}.")
            model_path = (
                output_path / "models" / f"{tag}_seed{seed}_selected.joblib"
            )
            joblib.dump(
                {
                    "preprocessor": pipe.inner,
                    "classifier": chosen["classifier"],
                    "calibrator": chosen["calibrator"],
                    "thresholds": thresholds,
                    "features": list(X.columns),
                    "source_dataset": source_dataset,
                    "seed": int(seed),
                    "model_family": chosen_row["model_family"],
                    "class_weight": chosen_row["class_weight"],
                    "calibration_method": chosen_row["calibration_method"],
                },
                model_path,
                compress=3,
            )
            selected = {
                "source_dataset": source_dataset,
                "seed": int(seed),
                "model_family": chosen_row["model_family"],
                "class_weight": chosen_row["class_weight"],
                "calibration_method": chosen_row["calibration_method"],
                "candidate_id": chosen_row["candidate_id"],
                "selection_metrics_at_10_percent_fpr": chosen_row,
                "thresholds": thresholds,
                **{
                    f"source_fpr_cap_{cap_key}_met": bool(
                        chosen["selection_rows"][cap_key]["fpr_cap_met"]
                    )
                    for cap_key in thresholds
                },
                "source_rows": int(len(X)),
                "source_sample_ids_sha256": _digest_strings(sample_ids),
                "source_cohort_sha256": _cohort_digest(X, y, sample_ids),
                "source_split_manifest": str(manifest_path.resolve()),
                "source_leakage_audit": str(audit_path.resolve()),
                "model_artifact": str(model_path.resolve()),
                "final_validation_metrics": final_validation_by_cap,
                "target_data_used_for_selection": False,
                "prior_adjustment": (
                    "not applied: no external deployment prior was specified"
                ),
            }
            _write_json(
                selected,
                output_path
                / "metrics"
                / f"{tag}_seed{seed}_frozen_selection.json",
            )
            source_results[(source_dataset, seed)] = {
                "selected": selected,
                "preprocessor": pipe,
                "classifier": chosen["classifier"],
                "calibrator": chosen["calibrator"],
                "thresholds": thresholds,
            }
            _log(
                f"Selected {source_dataset}/seed{seed}: "
                f"{chosen_row['candidate_id']}, "
                f"source selection recall={chosen_row['attack_recall']:.4f}.",
                output_path / "training.log",
            )

    _write_csv(
        pd.DataFrame(selection_rows),
        output_path / "metrics" / "source_selection_candidates.csv",
    )
    _write_csv(
        pd.DataFrame(final_validation_rows),
        output_path / "metrics" / "source_final_validation.csv",
    )

    target_cache: dict[tuple[str, int], tuple[pd.DataFrame, np.ndarray]] = {}
    target_manifest_rows = []
    target_rows = []
    for experiment, (source_role, target_role, target_dataset) in DIRECTIONS.items():
        source_dataset = "unsw" if source_role == "unsw_train" else source_role
        for seed in seeds:
            key = (target_role, seed)
            if key not in target_cache:
                if target_role in {"cic", "ton"} and key in source_data_cache:
                    target_cache[key] = source_data_cache[key]
                else:
                    if target_role == "unsw_test":
                        target_members = dataset_config["datasets"]["unsw"].get(
                            "target_archive_members"
                        )
                    else:
                        target_members = dataset_config["datasets"][
                            target_dataset
                        ].get("archive_members")
                    target_features = resolve_common_features(
                        mapping,
                        ["cic", "unsw"]
                        if {source_dataset, target_dataset} == {"cic", "unsw"}
                        else ["cic", "ton"]
                        if {source_dataset, target_dataset} == {"cic", "ton"}
                        else ["unsw", "ton"],
                    )
                    target_cache[key] = _load_role(
                        target_role,
                        target_dataset,
                        target_members,
                        target_features,
                        dataset_config,
                        experiment_config,
                        mapping,
                        seed,
                    )
            target_X, target_y = target_cache[key]
            target_ids = np.asarray(
                target_X.attrs["source_sample_ids"], dtype=str
            )
            cohort_digest = _cohort_digest(target_X, target_y, target_ids)
            target_manifest_rows.append(
                {
                    "experiment": experiment,
                    "seed": seed,
                    "target_dataset": target_dataset,
                    "rows": int(len(target_y)),
                    "sample_ids_sha256": _digest_strings(target_ids),
                    "cohort_sha256": cohort_digest,
                }
            )
            selected_bundle = source_results[(source_dataset, seed)]
            selected = selected_bundle["selected"]
            if list(target_X.columns) != list(selected_bundle["preprocessor"].inner.feature_names_in_):
                raise RuntimeError(
                    f"Target feature columns do not match frozen source model for {experiment}."
                )
            target_split = DataSplit(
                name=f"{experiment}_target_seed{seed}",
                role="target_test",
                X=selected_bundle["preprocessor"].transform(target_X),
                y=target_y,
                raw=target_X,
            )
            probabilities = selected_bundle["calibrator"].predict(
                selected_bundle["classifier"].predict_proba(target_split.X)[:, 1]
            )
            reset_audit()
            audit("final_evaluation", target_split)
            audit_path = (
                output_path
                / "leakage_audits"
                / f"{experiment}_seed{seed}_target.json"
            )
            if not leakage_report(audit_path):
                raise RuntimeError(
                    f"Target leakage audit failed for {experiment}/seed{seed}."
                )
            metrics, predictions = _target_metric_rows(
                experiment,
                seed,
                selected,
                target_split,
                probabilities,
                selected_bundle["thresholds"],
                cohort_digest,
            )
            for row in metrics:
                row["target_dataset"] = target_dataset
                row["target_leakage_audit"] = str(audit_path.resolve())
                target_rows.append(row)
            prediction_path = (
                output_path
                / "predictions"
                / f"{experiment}_seed{seed}_target.csv.gz"
            )
            predictions.to_csv(
                prediction_path,
                index=False,
                compression="gzip",
            )
            _log(
                f"Evaluated frozen {selected['candidate_id']} on {experiment}/seed{seed}.",
                output_path / "training.log",
            )

    target_frame = pd.DataFrame(target_rows)
    _write_csv(target_frame, output_path / "metrics" / "target_metrics.csv")
    _write_csv(
        pd.DataFrame(target_manifest_rows).drop_duplicates(
            subset=["seed", "target_dataset"]
        ),
        output_path / "metrics" / "target_cohorts.csv",
    )
    target_summary = []
    if not target_frame.empty:
        for (experiment, cap), group in target_frame.groupby(
            ["experiment", "source_fpr_cap"], sort=True
        ):
            target_summary.append(
                {
                    "experiment": experiment,
                    "source_fpr_cap": float(cap),
                    "seeds": int(group["seed"].nunique()),
                    "mean_balanced_accuracy": float(
                        group["balanced_accuracy"].mean()
                    ),
                    "worst_balanced_accuracy": float(
                        group["balanced_accuracy"].min()
                    ),
                    "mean_attack_recall": float(group["attack_recall"].mean()),
                    "worst_attack_recall": float(group["attack_recall"].min()),
                    "mean_fpr": float(group["fpr"].mean()),
                    "worst_fpr": float(group["fpr"].max()),
                    "gate_passes": int(
                        (
                            (group["balanced_accuracy"] >= 0.65)
                            & (group["attack_recall"] >= 0.65)
                            & (group["fpr"] <= 0.20)
                            & ~group["class_collapse"]
                        ).sum()
                    ),
                    "gate_evaluations": int(len(group)),
                }
            )
    _write_csv(
        pd.DataFrame(target_summary),
        output_path / "metrics" / "target_summary.csv",
    )
    run_config = {
        "status": "completed",
        "phase": "Steps 2 and 3: pair contracts and replacement classifier",
        "seeds": list(seeds),
        "full_frozen_seed_set": set(seeds) == set(SEEDS),
        "directions": list(DIRECTIONS),
        "pair_features": {
            "cic_unsw": resolve_common_features(mapping, ["cic", "unsw"]),
            "cic_ton": resolve_common_features(mapping, ["cic", "ton"]),
            "unsw_ton": resolve_common_features(mapping, ["unsw", "ton"]),
        },
        "derived_feature_set": "legacy",
        "source_split": {
            "train": 0.60,
            "calibration": 0.10,
            "selection": 0.10,
            "final_validation": 0.20,
            "group_disjoint": True,
        },
        "model_families": list(MODEL_FAMILIES),
        "class_weight_candidates": list(CLASS_WEIGHT_CANDIDATES),
        "calibration_methods": list(CALIBRATION_METHODS),
        "fpr_caps": list(FPR_CAPS),
        "threshold_objective": "maximum source attack recall under each source FPR cap",
        "model_selection": (
            "source selection attack recall at the 10% FPR cap; ties by balanced "
            "accuracy, macro-F1, lower FPR, then deterministic candidate name"
        ),
        "target_prior_adjustment": (
            "not applied; requires a predeclared external deployment prior"
        ),
        "target_data_used_for_selection": False,
        "target_evaluation": "after all source candidate selection and model freezing",
        "archive_records": archive_records,
        "results_directory": str(output_path.resolve()),
        "target_summary": target_summary,
        "git_commit": git_commit_hash(),
        "package_versions": {
            package: importlib.metadata.version(package)
            for package in ("numpy", "pandas", "scikit-learn", "joblib")
        },
    }
    _write_json(run_config, output_path / "run_config.json")
    return run_config


def _log(message: str, path: Path) -> None:
    line = f"{datetime.now(timezone.utc).isoformat()} {message}"
    print(line, flush=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(line + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(SEEDS),
        help="Frozen source-sampling and model seeds (default: 11 22 42).",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Override the configured per-dataset sampling cap.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional new output directory; it must not already exist.",
    )
    args = parser.parse_args()
    config = run(
        seeds=tuple(args.seeds),
        max_rows_per_dataset=args.max_rows,
        output_dir=args.output_dir,
    )
    print(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
