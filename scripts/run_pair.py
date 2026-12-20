"""Single-source / source-target experiment runner (Phases 6-10)."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.attacks.attack_evaluation import (
    active_controllable,
    bounds_from_source,
    is_valid_flow,
    paired_robustness_metrics,
    perturb,
    recompute_derived,
)
from src.attacks.label_attack import label_only_attack
from src.attacks.score_attack import score_attack
from src.attacks.transfer_attack import train_substitute_on_source, transfer_attack
from src.data.feature_mapping import (
    harmonise,
    load_mapping,
    make_labels,
    required_raw_columns,
    resolve_common_features,
)
from src.data.ingestion import load_dataset
from src.data.preprocessing import (
    apply_target,
    build_source,
    cross_split_duplicates,
    source_splits,
)
from src.data.synthetic import generate_synthetic_datasets
from src.defense.constraints import ConstraintValidator
from src.defense.domain_score import AEDomainScore, KNNDomainScore
from src.defense.risk_fusion import calibrate_weights_and_tau
from src.defense.selective_gate import (
    compare_selective_methods,
    evaluate_selective,
    risk_coverage_curve,
)
from src.defense.uncertainty import uncertainty
from src.evaluation.ablation import ABLATIONS, collapse_diagnostics, run_ablations
from src.defense.risk_fusion import aurc
from src.evaluation.cohort_evidence import feature_log
from src.evaluation.metrics import classification_metrics, cost_metrics
from src.evaluation.plotting import plot_rc
from src.explainability.explanation_trigger import choose_tau_e, compare_strategies
from src.explainability.reliability import consistency, deletion_fidelity, stability
from src.explainability.shap_explainer import RFShap
from src.models.baselines import get_models, train_sklearn
from src.models.calibration import ProbCalibrator
from src.models.dl_models import TorchClassifierWrapper, mlp_proba, train_mlp
from src.models.random_forest import tune_rf
from src.monitoring.population_drift import WindowDriftMonitor
from src.qacs import QACSConfig, QACSIDS
from src.utils.io import ensure_dir, git_commit_hash, load_yaml, save_json
from src.utils.leakage import audit, leakage_report, reset_audit
from src.utils.seed import set_seed

EXPERIMENTS = {
    "E1": ("cic", "unsw"),
    "E1-FE2": ("cic", "unsw"),
    "E2": ("cic", "ton"),
    "E3": ("unsw", "cic"),
    "E4": ("unsw", "ton"),
    "E5": ("ton", "cic"),
    "E6": ("ton", "unsw"),
}

THRESHOLD_GRID = (
    0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.43, 0.45, 0.50,
    0.55, 0.60, 0.65, 0.70,
)


def select_source_threshold(
    y_val: np.ndarray,
    p_val: np.ndarray,
    max_fpr: float | None = None,
    objective: str = "macro_f1",
) -> float:
    """Choose a threshold on source validation using a declared metric and optional FPR cap."""
    from sklearn.metrics import f1_score, recall_score

    if max_fpr is not None and not 0.0 <= max_fpr <= 1.0:
        raise ValueError("max_fpr must be between 0 and 1.")
    if objective not in {"macro_f1", "attack_recall"}:
        raise ValueError("objective must be 'macro_f1' or 'attack_recall'.")
    candidates = np.round(np.arange(0.05, 0.991, 0.01), 2)
    labels = np.asarray(y_val, dtype=int)
    probabilities = np.asarray(p_val, dtype=float)
    eligible = []
    scores = []
    for threshold in candidates:
        predicted = probabilities >= threshold
        tn = int(((labels == 0) & (~predicted)).sum())
        fp = int(((labels == 0) & predicted).sum())
        fpr = fp / max(tn + fp, 1)
        if max_fpr is None or fpr <= max_fpr:
            eligible.append(threshold)
            if objective == "macro_f1":
                scores.append(f1_score(labels, predicted, average="macro", zero_division=0))
            else:
                scores.append(recall_score(labels, predicted, zero_division=0))
    if not eligible:
        raise ValueError("No source-validation threshold satisfies the FPR cap.")
    best_score = max(scores)
    tied = [
        threshold
        for threshold, score in zip(eligible, scores)
        if np.isclose(score, best_score)
    ]
    return float(min(tied, key=lambda threshold: abs(threshold - 0.5)))


def analyze_thresholds(y_true: np.ndarray, probabilities: np.ndarray) -> pd.DataFrame:
    """Report classification trade-offs at fixed thresholds; never use target rows to select."""
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    rows = []
    for threshold in THRESHOLD_GRID:
        predicted = (probabilities >= threshold).astype(int)
        tn, fp, fn, tp = (
            int(((y_true == actual) & (predicted == guess)).sum())
            for actual, guess in ((0, 0), (0, 1), (1, 0), (1, 1))
        )
        rows.append(
            {
                "threshold": threshold,
                "accuracy": accuracy_score(y_true, predicted),
                "macro_f1": f1_score(
                    y_true, predicted, average="macro", zero_division=0
                ),
                "attack_precision": precision_score(
                    y_true, predicted, zero_division=0
                ),
                "attack_recall": recall_score(y_true, predicted, zero_division=0),
                "fpr": fp / max(tn + fp, 1),
                "balanced_accuracy": balanced_accuracy_score(y_true, predicted),
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
            }
        )
    return pd.DataFrame(rows)


def baseline_rf_parameters(required: bool = True) -> dict | None:
    """Read the frozen E1 Random Forest parameters for controlled feature ablations."""
    details_path = Path("experiments/E1_baseline_v2/run_details.json")
    if not details_path.is_file():
        if required:
            raise FileNotFoundError(
                "Run scripts/freeze_e1_baseline.py before starting E1-FE2."
            )
        return None
    with details_path.open("r", encoding="utf-8") as file:
        details = json.load(file)
    # Worker count is an execution setting, not a learned/model hyperparameter.
    # Reuse the frozen estimator settings while respecting the current laptop's
    # bounded, portable n_jobs configuration.
    params = dict(details["random_forest_parameters"])
    params.pop("n_jobs", None)
    return params


def _write_cic_sampling_report(
    raw_df: pd.DataFrame,
    X_harm: pd.DataFrame,
    labels: np.ndarray,
    ds_info: dict,
    seed: int,
) -> None:
    """Record per-member CIC sample and class/category representation."""
    if "__source_member" not in raw_df.columns:
        return
    report_dir = Path("results/reports")
    report_dir.mkdir(parents=True, exist_ok=True)
    label_col = ds_info["label_col"]
    member_rows = raw_df.attrs.get("ingestion", {}).get("rows_seen_by_member", {})
    sampled = raw_df[["__source_member"]].copy()
    sampled["binary_label"] = labels
    label_counts = sampled.groupby(
        ["__source_member", "binary_label"], dropna=False
    ).size()
    features_with_label = X_harm.copy()
    features_with_label["__binary_label"] = labels
    duplicates = features_with_label.duplicated().groupby(
        raw_df["__source_member"], sort=False
    ).sum()

    rows = []
    category_rows = []
    for member, group in raw_df.groupby("__source_member", sort=True):
        counts = group[label_col].astype(str).value_counts(dropna=False)
        rows.append(
            {
                "archive_member": member,
                "original_rows": int(member_rows.get(member, len(group))),
                "sampled_rows": int(len(group)),
                "sampled_normal": int(label_counts.get((member, 0), 0)),
                "sampled_attack": int(label_counts.get((member, 1), 0)),
                "sampled_duplicate_feature_label_rows": int(duplicates.get(member, 0)),
                "sampled_missing_feature_values": int(
                    X_harm.loc[group.index].isna().sum().sum()
                ),
            }
        )
        for category, count in counts.items():
            category_rows.append(
                {
                    "archive_member": member,
                    "attack_category": category,
                    "sampled_rows": int(count),
                }
            )
    pd.DataFrame(rows).to_csv(
        report_dir / f"cic_sampling_seed{seed}.csv", index=False
    )
    pd.DataFrame(category_rows).to_csv(
        report_dir / f"cic_attack_categories_seed{seed}.csv", index=False
    )


def load_harmonised_data(
    datasets: list[str],
    exp_cfg: dict,
    ds_cfg: dict,
    mp: dict,
    synthetic: bool = False,
    synthetic_rows: int = 3000,
    seed: int = 42,
    feature_set: str = "legacy",
    features_by_dataset: dict[str, list[str]] | None = None,
    archive_members_by_dataset: dict[str, list[str]] | None = None,
    dataset_aliases: dict[str, str] | None = None,
    include_source_row: bool = False,
    write_sampling_report: bool = True,
) -> dict[str, tuple[pd.DataFrame, np.ndarray, pd.Series | None]]:
    """Load and harmonise datasets once, keeping raw memory low."""
    aliases = dataset_aliases or {}
    default_features = resolve_common_features(
        mp, [aliases.get(ds, ds) for ds in datasets], allow_unverified=synthetic
    )
    raw_map = (
        generate_synthetic_datasets(n_per_ds=synthetic_rows, seed=seed)
        if synthetic
        else {}
    )

    out = {}
    for ds in datasets:
        canonical_ds = aliases.get(ds, ds)
        feats = (features_by_dataset or {}).get(ds, default_features)
        if synthetic:
            raw_df = raw_map[canonical_ds]
        else:
            ds_info = ds_cfg["datasets"][canonical_ds]
            usecols = required_raw_columns(mp, canonical_ds, feats)
            cat_col = ds_info.get("attack_cat_col")
            if cat_col and cat_col not in usecols:
                usecols.append(cat_col)
            raw_df = load_dataset(
                ds_info["dir"],
                usecols=usecols,
                max_rows=exp_cfg.get("max_rows_per_dataset"),
                seed=seed,
                members=(archive_members_by_dataset or {}).get(
                    ds, ds_info.get("archive_members")
                ),
                include_source_row=include_source_row,
            )

        X_harm = harmonise(raw_df, canonical_ds, mp, feats, feature_set=feature_set)
        y = make_labels(raw_df, canonical_ds, mp)
        if canonical_ds == "cic" and not synthetic and write_sampling_report:
            _write_cic_sampling_report(
                raw_df, X_harm, y, ds_cfg["datasets"][canonical_ds], seed
            )
        source_groups = pd.util.hash_pandas_object(
            X_harm, index=False
        ).to_numpy()
        X_harm.attrs["source_groups"] = source_groups
        X_harm.attrs["source_member_counts"] = raw_df.attrs.get(
            "ingestion", {}
        ).get("sampled_rows_by_member", {})
        if include_source_row and not synthetic:
            X_harm.attrs["source_sample_ids"] = (
                raw_df["__source_member"].astype(str)
                + "::row="
                + raw_df["__source_row_number"].astype(str)
            ).to_numpy()
            X_harm.attrs["source_member_names"] = (
                raw_df["__source_member"].astype(str).to_numpy()
            )
            X_harm.attrs["source_row_numbers"] = raw_df[
                "__source_row_number"
            ].to_numpy(dtype=np.int64)

        cat_col = ds_cfg["datasets"][canonical_ds].get("attack_cat_col")
        atk_cats = (
            raw_df[cat_col].astype(str)
            if (cat_col and cat_col in raw_df.columns)
            else None
        )
        out[ds] = (X_harm, y, atk_cats)
    return out


def prepare_source_system(
    src: str,
    X_raw: pd.DataFrame,
    y: np.ndarray,
    atk_cats: pd.Series | None,
    seed: int,
    exp_cfg: dict,
    model_cfg: dict,
    run_baselines: bool = True,
    tune: bool = False,
    save_models: bool = True,
    processed_root: str = "results/processed",
    rf_params_override: dict | None = None,
    artifact_tag: str | None = None,
):
    """Fit preprocessor, baselines, calibrated RF, domain score, and risk config on source only."""
    cat_cols = [c for c in ["protocol"] if c in X_raw.columns]
    num_cols = [c for c in X_raw.columns if c not in cat_cols]

    source_groups = X_raw.attrs.get("source_groups")
    if source_groups is None:
        source_groups = pd.util.hash_pandas_object(
            X_raw, index=False
        ).to_numpy()
    else:
        source_groups = np.asarray(source_groups)
    if len(source_groups) != len(X_raw):
        raise ValueError("Source features and split groups must have the same length.")

    idx = np.arange(len(X_raw))
    within_size = float(exp_cfg.get("test_size_within", 0.2))
    if within_size:
        dev_idx, within_idx = source_splits(
            X_raw, y, seed=seed, val_size=within_size, groups=source_groups
        )
    else:
        dev_idx, within_idx = idx, np.array([], dtype=int)
    X_dev = X_raw.iloc[dev_idx].reset_index(drop=True)
    y_dev = y[dev_idx]
    cats_dev = atk_cats.iloc[dev_idx].reset_index(drop=True) if atk_cats is not None else None

    pipe, s_train, s_val = build_source(
        X_dev,
        y_dev,
        num_cols,
        cat_cols,
        seed=seed,
        val_size=exp_cfg.get("val_size", 0.2),
        groups=source_groups[dev_idx],
        save_dir=processed_root if save_models else None,
        tag=artifact_tag or src,
        attack_cats=cats_dev,
        shift_validation=bool(exp_cfg.get("risk", {}).get("shift_validation", True)),
    )
    within_test = (
        apply_target(
            pipe,
            X_raw.iloc[within_idx].reset_index(drop=True),
            y[within_idx],
            tag=f"{src}_within",
        )
        if len(within_idx)
        else None
    )

    baseline_rows = []
    if run_baselines and within_test is not None:
        models = get_models(seed=seed, model_cfg=model_cfg.get("baselines"))
        for mname, mdl in models.items():
            if mname == "random_forest" and rf_params_override:
                supported = mdl.get_params()
                mdl.set_params(
                    **{
                        key: value
                        for key, value in rf_params_override.items()
                        if key in supported and key != "random_state"
                    },
                    random_state=seed,
                )
            fitted, tr_s = train_sklearn(mname, mdl, s_train)
            p_w = fitted.predict_proba(within_test.X)[:, 1]
            cm = classification_metrics(within_test.y, p_w)
            cost = cost_metrics(fitted, within_test.X[: min(500, len(within_test.X))], predict_fn=fitted.predict_proba)
            baseline_rows.append(
                {
                    "source": src,
                    "seed": seed,
                    "model": mname,
                    "train_time_s": tr_s,
                    **cm,
                    **cost,
                }
            )
            if mname == "random_forest":
                rf = fitted
        # PyTorch MLP baseline (if torch is available)
        try:
            mlp_cfg = model_cfg.get("baselines", {}).get("mlp", {})
            import time

            t0 = time.perf_counter()
            mlp_m = train_mlp(
                s_train,
                s_val,
                hidden=tuple(mlp_cfg.get("hidden", [128, 64])),
                dropout=float(mlp_cfg.get("dropout", 0.2)),
                epochs=int(mlp_cfg.get("epochs", 40)),
                lr=float(mlp_cfg.get("lr", 1e-3)),
                bs=int(mlp_cfg.get("batch_size", 512)),
                patience=int(mlp_cfg.get("patience", 5)),
                seed=seed,
            )
            tr_mlp = time.perf_counter() - t0
            p_mlp = mlp_proba(mlp_m, within_test.X)
            cm_mlp = classification_metrics(within_test.y, p_mlp)
            wrap = TorchClassifierWrapper(mlp_m)
            cost_mlp = cost_metrics(mlp_m.state_dict(), within_test.X[: min(500, len(within_test.X))], predict_fn=wrap.predict_proba)
            baseline_rows.append(
                {
                    "source": src,
                    "seed": seed,
                    "model": "mlp_pytorch",
                    "train_time_s": tr_mlp,
                    **cm_mlp,
                    **cost_mlp,
                }
            )
        except ImportError:
            pass
    else:
        rf_mdl = get_models(seed=seed, model_cfg=model_cfg.get("baselines"))["random_forest"]
        if rf_params_override:
            supported = rf_mdl.get_params()
            rf_mdl.set_params(
                **{
                    key: value
                    for key, value in rf_params_override.items()
                    if key in supported and key != "random_state"
                },
                random_state=seed,
            )
        rf, _ = train_sklearn("random_forest", rf_mdl, s_train)

    if tune:
        tcfg = model_cfg.get("tuning", {})
        _, rf, _ = tune_rf(
            s_train,
            s_val,
            n_iter=int(tcfg.get("n_iter", 10)),
            seed=seed,
            space=tcfg.get("space"),
        )

    cal_method = exp_cfg.get("calibration", {}).get("method", "isotonic")
    p_val_raw = rf.predict_proba(s_val.X)[:, 1]
    cal = ProbCalibrator(method=cal_method).fit(p_val_raw, s_val.y, s_val, legacy=True)
    p_val = cal.predict(p_val_raw)
    decision_threshold = select_source_threshold(
        s_val.y,
        p_val,
        max_fpr=exp_cfg.get("source_fpr_cap"),
        objective=exp_cfg.get("threshold_objective", "macro_f1"),
    )
    if save_models:
        Path("results/tables").mkdir(parents=True, exist_ok=True)
        analyze_thresholds(s_val.y, p_val).to_csv(
            f"results/tables/threshold_analysis_{src}_s{seed}.csv", index=False
        )

    rcfg = exp_cfg.get("risk", {})
    if rcfg.get("domain_score", "knn") == "ae":
        dom = AEDomainScore(seed=seed).fit(s_train, s_val)
    else:
        dom = KNNDomainScore(
            k=int(rcfg.get("knn_k", 5)),
            max_ref=int(rcfg.get("max_ref", 50_000)),
            seed=seed,
        ).fit(s_train, s_val)

    val_checker = ConstraintValidator("configs/constraints.yaml")
    U_val = uncertainty(p_val)
    D_val = dom.score(s_val.X)
    V_val, hard_val = val_checker.score(s_val.raw)
    correct_val = (p_val >= decision_threshold).astype(int) == s_val.y

    cal_risk = calibrate_weights_and_tau(
        U_val,
        D_val,
        V_val,
        hard_val,
        correct_val,
        s_val,
        target_coverage=float(rcfg.get("target_coverage", 0.8)),
        step=float(rcfg.get("simplex_step", 0.1)),
    )
    w = cal_risk["weights"]
    R_val = w[0] * U_val + w[1] * D_val + w[2] * V_val
    tau_e = choose_tau_e(
        R_val,
        hard_val,
        s_val,
        budget=float(exp_cfg.get("xai", {}).get("tau_e_budget", 0.2)),
    )

    qcfg = QACSConfig(
        weights=w,
        tau=cal_risk["tau"],
        tau_e=tau_e,
        threshold=decision_threshold,
    )
    system = QACSIDS(pipe, rf, cal, uncertainty, dom, val_checker, qcfg)

    if save_models:
        from sklearn.metrics import classification_report, confusion_matrix

        report_dir = Path("results/reports")
        report_dir.mkdir(parents=True, exist_ok=True)
        save_json(
            {
                "experiment": artifact_tag or src,
                "source": src,
                "seed": seed,
                "role": "source_validation",
                "threshold": decision_threshold,
                "source_fpr_cap": exp_cfg.get("source_fpr_cap"),
                "threshold_objective": exp_cfg.get("threshold_objective", "macro_f1"),
                "metrics": classification_metrics(
                    s_val.y, p_val, thr=decision_threshold
                ),
                "classification_report": classification_report(
                    s_val.y,
                    (p_val >= decision_threshold).astype(int),
                    labels=[0, 1],
                    target_names=["Benign", "Attack"],
                    output_dict=True,
                    zero_division=0,
                ),
                "confusion_matrix": confusion_matrix(
                    s_val.y, (p_val >= decision_threshold).astype(int), labels=[0, 1]
                ).tolist(),
            },
            report_dir / f"source_validation_{artifact_tag or src}_s{seed}.json",
        )

        importances = getattr(rf, "feature_importances_", None)
        if importances is not None:
            names = pipe.inner.get_feature_names_out()
            pd.DataFrame({"feature": names, "importance": importances}).sort_values(
                "importance", ascending=False
            ).to_csv(
                report_dir / f"feature_importance_{artifact_tag or src}_s{seed}.csv",
                index=False,
            )

        system.save_bundle(
            f"models/{artifact_tag or src}_s{seed}",
            metadata={
                "source": src,
                "artifact_tag": artifact_tag or src,
                "seed": seed,
                "features": list(X_raw.columns),
                "source_group_count": int(np.unique(source_groups).size),
                "source_split_strategy": "duplicate_grouped",
                "shift_validation_applied": bool(
                    exp_cfg.get("risk", {}).get("shift_validation", True)
                    and source_groups is None
                ),
                "source_fpr_cap": exp_cfg.get("source_fpr_cap"),
                "threshold_objective": exp_cfg.get("threshold_objective", "macro_f1"),
                "decision_threshold": decision_threshold,
                "source_member_counts": X_raw.attrs.get(
                    "source_member_counts", {}
                ),
                "git_commit": git_commit_hash(),
                "cross_split_dups_train_val": cross_split_duplicates(s_train.raw, s_val.raw),
            },
        )

    # Evaluate within-dataset RF & QACS on held-out source test (for H1 comparison)
    within_summary = None
    if within_test is not None:
        dec_w = system.decide(within_test.raw)
        within_cls = classification_metrics(
            within_test.y,
            dec_w["p"],
            thr=system.cfg.threshold,
        )
        within_sel = evaluate_selective(
            within_test.y,
            dec_w["p"],
            dec_w["R"],
            dec_w["hard_invalid"],
            system.cfg.tau,
            threshold=system.cfg.threshold,
        )
        within_summary = {
            "experiment": f"WITHIN_{artifact_tag or src}",
            "source": src,
            "target": src,
            "seed": seed,
            **within_cls,
            **within_sel,
        }

    return {
        "system": system,
        "s_train": s_train,
        "s_val": s_val,
        "U_val": U_val,
        "D_val": D_val,
        "V_val": V_val,
        "hard_val": hard_val,
        "correct_val": correct_val,
        "decision_threshold": decision_threshold,
        "source_member_counts": X_raw.attrs.get("source_member_counts", {}),
        "baseline_rows": baseline_rows,
        "within_summary": within_summary,
    }


def evaluate_target_pair(
    exp_id: str,
    src: str,
    tgt: str,
    src_bundle: dict,
    X_tgt_raw: pd.DataFrame,
    y_tgt: np.ndarray,
    seed: int,
    exp_cfg: dict,
    stages: set[str],
    make_plots: bool = True,
    attack_categories: pd.Series | None = None,
) -> dict:
    """Evaluate a frozen source bundle on one target dataset across requested stages."""
    system: QACSIDS = src_bundle["system"]
    t_test = apply_target(system.pre, X_tgt_raw, y_tgt, tag=tgt)
    audit("final_evaluation", t_test)

    dec = system.decide(t_test.raw)
    masks = {"hard_invalid": dec["hard_invalid"]}
    if attack_categories is not None:
        from sklearn.metrics import classification_report, confusion_matrix

        pred_dir = Path("results/predictions")
        report_dir = Path("results/reports")
        pred_dir.mkdir(parents=True, exist_ok=True)
        report_dir.mkdir(parents=True, exist_ok=True)
        categories = pd.Series(attack_categories).reset_index(drop=True).astype(str)
        if len(categories) != len(t_test.y):
            raise ValueError("Target attack categories and target rows must align.")
        pd.DataFrame(
            {
                "target_row_index": np.arange(len(t_test.y)),
                "accept": dec["accept"],
                "hard_invalid": dec["hard_invalid"],
                "risk": dec["R"],
                **src_bundle.get("lineage", {}),
                "actual_label": t_test.y,
                "attack_probability": dec["p"],
                "predicted_label": dec["label"],
                "attack_category": categories,
            }
        ).to_csv(pred_dir / f"{exp_id}_s{seed}.csv", index=False)
        attack_mask = (t_test.y == 1)
        category_rows = []
        for category in sorted(categories[attack_mask].unique()):
            mask = attack_mask & (categories.to_numpy() == category)
            n = int(mask.sum())
            tp = int((dec["label"][mask] == 1).sum())
            category_rows.append(
                {
                    "experiment": exp_id,
                    "source": src,
                    "target": tgt,
                    "seed": seed,
                    "attack_category": category,
                    "support": n,
                    "detected": tp,
                    "missed": n - tp,
                    "attack_recall": tp / n if n else float("nan"),
                }
            )
        pd.DataFrame(category_rows).to_csv(
            report_dir / f"attack_categories_{exp_id}_s{seed}.csv", index=False
        )
        save_json(
            {
                "experiment": exp_id,
                "source": src,
                "target": tgt,
                "seed": seed,
                "threshold": system.cfg.threshold,
                "classification_report": classification_report(
                    t_test.y,
                    dec["label"],
                    labels=[0, 1],
                    target_names=["Benign", "Attack"],
                    output_dict=True,
                    zero_division=0,
                ),
                "confusion_matrix": confusion_matrix(
                    t_test.y, dec["label"], labels=[0, 1]
                ).tolist(),
            },
            report_dir / f"classification_{exp_id}_s{seed}.json",
        )
    cls_m = classification_metrics(
        t_test.y,
        dec["p"],
        thr=system.cfg.threshold,
    )
    Path("results/tables").mkdir(parents=True, exist_ok=True)
    analyze_thresholds(t_test.y, dec["p"]).to_csv(
        f"results/tables/target_threshold_diagnostics_{exp_id}_s{seed}.csv",
        index=False,
    )
    sel_m = evaluate_selective(
        t_test.y,
        dec["p"],
        dec["R"],
        dec["hard_invalid"],
        system.cfg.tau, masks=masks,
        threshold=system.cfg.threshold,
    )
    if not np.array_equal(masks["main"], dec["accept"]):
        raise ValueError("Deployment and evaluation gates disagree")

    transformed_names = system.pre.inner.get_feature_names_out().tolist()
    drift = WindowDriftMonitor(
        src_bundle["s_train"].X, transformed_names
    ).evaluate(t_test.X)
    main_row = {
        "experiment": exp_id,
        "source": src,
        "target": tgt,
        "seed": seed,
        "feature_count": int(t_test.raw.shape[1]),
        "features": list(t_test.raw.columns),
        "decision_threshold": system.cfg.threshold,
        "source_fpr_cap": exp_cfg.get("source_fpr_cap"),
        "target_rows": int(len(t_test.y)),
        "source_member_counts": src_bundle.get("source_member_counts", {}),
        "target_member_counts": X_tgt_raw.attrs.get("source_member_counts", {}),
        **cls_m,
        **sel_m,
        "mean_psi": drift["mean_psi"],
        "mean_ks": drift["mean_ks"],
    }

    ablation_rows = []
    risk_rows = []
    selective_rows = []
    if stages & {"risk_engine", "all"}:
        covs = exp_cfg.get("coverage_points", [0.5, 0.7, 0.8, 0.9])
        ablation_rows, calibrated = run_ablations(
            src_bundle["U_val"],
            src_bundle["D_val"],
            src_bundle["V_val"],
            src_bundle["hard_val"],
            src_bundle["correct_val"],
            src_bundle["s_val"],
            t_test.y,
            dec["p"],
            dec["U"],
            dec["D"],
            dec["V"],
            dec["hard_invalid"],
            coverages=covs, masks=masks,
            target_cov_cal=float(exp_cfg.get("risk", {}).get("target_coverage", 0.8)),
            step=float(exp_cfg.get("risk", {}).get("simplex_step", 0.1)),
            threshold=system.cfg.threshold,
        )
        for r in ablation_rows:
            r.update({"experiment": exp_id, "source": src, "target": tgt, "seed": seed})
        correct = dec["label"] == t_test.y
        risk_signals = (dec["U"], dec["D"], dec["V"])
        for name in ABLATIONS:
            weights = calibrated[name]["weights"]
            risk = sum(weight * signal for weight, signal in zip(weights, risk_signals))
            risk_rows.append({
                "method": name,
                "aurc": aurc(correct, risk),
                "collapse": collapse_diagnostics(risk)["collapse"],
                "experiment": exp_id,
                "source": src,
                "target": tgt,
                "seed": seed,
            })

        selective_rows = compare_selective_methods(
            t_test.y,
            dec["p"],
            dec["U"],
            dec["R"],
            dec["hard_invalid"],
            coverages=covs,
            threshold=system.cfg.threshold,
            source_U=src_bundle["U_val"],
            source_R=(
                system.cfg.weights[0] * src_bundle["U_val"]
                + system.cfg.weights[1] * src_bundle["D_val"]
                + system.cfg.weights[2] * src_bundle["V_val"]
            ),
            source_hard=src_bundle["hard_val"], masks=masks,
        )
        for r in selective_rows:
            r.update({
                "experiment": exp_id,
                "source": src,
                "target": tgt,
                "seed": seed,
                "auto_recall": main_row["attack_recall"],
            })

        if make_plots:
            c_u, r_u = risk_coverage_curve(
                t_test.y,
                dec["p"],
                dec["U"],
                dec["hard_invalid"],
                threshold=system.cfg.threshold,
            )
            c_q, r_q = risk_coverage_curve(
                t_test.y,
                dec["p"],
                dec["R"],
                dec["hard_invalid"],
                threshold=system.cfg.threshold,
            )
            rf_err = float((dec["label"] != t_test.y).mean())
            plot_rc(
                {
                    "RF (no abstention)": (np.array([1.0]), np.array([rf_err])),
                    "Uncertainty only U(x)": (c_u, r_u),
                    "QACS three-signal R(x)": (c_q, r_q),
                },
                f"results/graphs/risk_coverage_{exp_id}_s{seed}.png",
                title=f"Risk-Coverage: {exp_id} ({src} -> {tgt})",
            )

    attack_rows = []
    attack_flow_rows = []
    robustness_quality_rows = []
    adv_valid_raw = None
    if stages & {"attacks", "all"}:
        acfg = exp_cfg.get("attacks", {})
        ctrl = active_controllable(src_bundle["s_train"].raw.columns)
        bounds = bounds_from_source(src_bundle["s_train"].raw, ctrl)
        rng = np.random.default_rng(seed)
        # Select ground-truth attack flows without conditioning on model outcomes.
        attack_idx = np.flatnonzero(t_test.y == 1)
        n_atk_flows = int(acfg.get("n_flows", 200))
        if stages & {"attacks", "all"}:
            if len(attack_idx) < n_atk_flows:
                raise RuntimeError(
                    f"{exp_id} seed={seed} has {len(attack_idx)} target attack flows; "
                    f"exactly {n_atk_flows} are required."
                )
            if not ctrl:
                raise RuntimeError("No controllable features are available for attacks.")
        if len(attack_idx) > 0 and ctrl:
            chosen = rng.choice(attack_idx, min(n_atk_flows, len(attack_idx)), replace=False)
            validator_fn = lambda df_row: is_valid_flow(system.val, df_row)
            # Transfer attacker rows come exclusively from the source training partition.
            attacker_pool = src_bundle["s_train"].raw

            cols_num = [c for c in t_test.raw.columns if c != "protocol"]
            collected_adv_pairs = {}

            if stages & {"attacks", "all"}:
                from joblib import hash as joblib_hash
                from src.attacks import attack_checkpoint as attack_ckpt
                from src.attacks.query_budget import QueryBudget

                model_hash = hashlib.sha256(
                    joblib_hash(system.clf).encode("utf-8")
                ).hexdigest()
                feature_hash = attack_ckpt.hash_features(
                    list(t_test.raw.columns),
                    Path(__file__).resolve().parents[1] / "configs" / "feature_mapping.yaml",
                )
                run_attack_dir = Path("results/runs/gap_evidence") / f"{exp_id}_s{seed}" / "attacks"
                ensure_dir(run_attack_dir)
                chosen_ids = [int(i) for i in chosen]
                for budget in acfg.get("budgets", [25, 50, 100, 250]):
                    for atype in acfg.get("types", ["transfer", "score", "label"]):
                        rng_config = np.random.default_rng(
                            np.random.SeedSequence([
                                int(seed),
                                int(budget),
                                {"transfer": 0, "score": 1, "label": 2}[atype],
                            ])
                        )
                        config_payload = {
                            "experiment": exp_id,
                            "seed": seed,
                            "attack_type": atype,
                            "budget": int(budget),
                            "target_indices": chosen_ids,
                            "n_flows": n_atk_flows,
                            "controllable": ctrl,
                            "features": list(t_test.raw.columns),
                            "data_mode": "synthetic" if exp_cfg.get("_synthetic") else "real",
                            "archive_metadata": exp_cfg.get("_archive_metadata", {}),
                            "sampling_seed": 11,
                        }
                        config_hash = hashlib.sha256(
                            json.dumps(
                                config_payload, sort_keys=True, default=str
                            ).encode("utf-8")
                        ).hexdigest()
                        saved = attack_ckpt.load_checkpoint(
                            exp_id, seed, atype, int(budget)
                        )
                        if saved and saved.get("status") == "completed":
                            attack_ckpt.verify_checkpoint_hashes(
                                exp_id, seed, atype, int(budget), model_hash,
                                feature_hash, config_hash,
                            )
                            if (
                                saved.get("requested_samples") != n_atk_flows
                                or saved.get("completed_samples") != n_atk_flows
                                or not saved.get("result_row")
                            ):
                                raise RuntimeError(
                                    f"Invalid completed attack checkpoint for "
                                    f"{exp_id}/{seed}/{atype}/Q{budget}"
                                )
                            attack_rows.append(saved["result_row"])
                            cached_flows = saved.get("flow_results", [])
                            attack_flow_rows.extend(cached_flows)
                            for flow in cached_flows:
                                if int(flow.get("valid", 0)) > 0:
                                    clean = pd.DataFrame(
                                        [json.loads(flow["original_features"])]
                                    )
                                    adversarial = pd.DataFrame(
                                        [json.loads(flow["modified_features"])]
                                    )
                                    collected_adv_pairs[
                                        (
                                            int(flow["target_row_index"]),
                                            hashlib.sha256(
                                                adversarial.to_json(
                                                    orient="values",
                                                    double_precision=15,
                                                ).encode("utf-8")
                                            ).hexdigest(),
                                        )
                                    ] = (adversarial, clean)
                            continue

                        attack_ckpt.save_checkpoint(
                            exp_id, seed, atype, int(budget),
                            {"attempted": 0, "valid": 0, "invalid": 0,
                             "deployed_queries": 0, "surrogate_training_rows": 0},
                            model_hash, feature_hash, n_atk_flows, 0,
                            status="running", config_hash=config_hash,
                        )

                        sub_bundle = None
                        surrogate_training_rows = 0
                        surrogate_training_time_s = 0.0
                        if atype == "transfer":
                            try:
                                surrogate_start = time.perf_counter()
                                src_X_num = attacker_pool[cols_num].to_numpy(dtype=float)
                                src_y = src_bundle["s_train"].y.astype(np.float32)
                                sub_bundle = train_substitute_on_source(
                                    src_X_num,
                                    src_y,
                                    seed=seed,
                                    epochs=int(acfg.get("substitute_epochs", 60)),
                                )
                                surrogate_training_rows = int(sub_bundle[3])
                                surrogate_training_time_s = time.perf_counter() - surrogate_start
                            except ImportError as exc:
                                raise RuntimeError(
                                    "Transfer-attack evidence requires PyTorch."
                                ) from exc

                        n_succ = n_flagged_ins = total_valid = total_invalid = total_q = 0
                        total_attempted = 0
                        max_queries = 0
                        perturbation_distances = []
                        flow_results = []
                        for idx_row in chosen:
                            x0 = t_test.raw.iloc[idx_row]
                            try:
                                if atype == "transfer":
                                    qb = QueryBudget(budget)
                                    res = transfer_attack(
                                        system, sub_bundle, x0, cols_num, ctrl, bounds,
                                        validator_fn, qb,
                                    )
                                elif atype == "score":
                                    res = score_attack(
                                        system, x0, ctrl, bounds, validator_fn, budget, rng_config
                                    )
                                else:
                                    res = label_only_attack(
                                        system, x0, ctrl, bounds, validator_fn, budget, rng_config
                                    )
                            except Exception:
                                incomplete = {
                                    "attempted": total_attempted,
                                    "valid": total_valid,
                                    "invalid": total_invalid,
                                    "deployed_queries": total_q,
                                    "surrogate_training_rows": surrogate_training_rows,
                                }
                                attack_ckpt.save_checkpoint(
                                    exp_id, seed, atype, int(budget), incomplete,
                                    model_hash, feature_hash, n_atk_flows,
                                    len(flow_results), status="incomplete",
                                    config_hash=config_hash, flow_results=flow_results,
                                )
                                raise
                            accounting = res.get("budget_accounting", {})
                            attempted = int(accounting.get("attempted", res["valid"] + res["invalid"]))
                            if attempted > int(budget):
                                raise RuntimeError(
                                    f"{atype} exceeded its per-flow attempt budget {budget}"
                                )
                            if attempted != int(res["valid"]) + int(res["invalid"]):
                                raise RuntimeError("Attack attempt accounting is inconsistent.")
                            if int(res["queries"]) > attempted:
                                raise RuntimeError("Deployed queries exceed perturbation attempts.")
                            total_attempted += attempted
                            n_succ += int(res["success"])
                            n_flagged_ins += int(res["flagged_inspect"])
                            total_valid += int(res["valid"])
                            total_invalid += int(res["invalid"])
                            total_q += int(res["queries"])
                            max_queries = max(max_queries, int(res["queries"]))
                            if "x" in res:
                                common_numeric = [
                                    name for name in res["x"].index
                                    if name in x0.index
                                    and pd.api.types.is_numeric_dtype(res["x"][name])
                                    and pd.api.types.is_numeric_dtype(x0[name])
                                ]
                                perturbation_distances.append(
                                    float(
                                        np.linalg.norm(
                                            res["x"][common_numeric].to_numpy(dtype=float)
                                            - x0[common_numeric].to_numpy(dtype=float)
                                        )
                                    )
                                )
                            if res["valid"] > 0 and len(collected_adv_pairs) < 200:
                                adv_frame = recompute_derived(res["x"].to_frame().T)
                                adv_clean_frame = recompute_derived(x0.to_frame().T)
                                adv_frame.attrs = {}
                                adv_clean_frame.attrs = {}
                                pair_key = (
                                    int(idx_row),
                                    hashlib.sha256(
                                        adv_frame.to_json(
                                            orient="values", double_precision=15
                                        ).encode("utf-8")
                                    ).hexdigest(),
                                )
                                collected_adv_pairs[pair_key] = (
                                    adv_frame,
                                    adv_clean_frame,
                                )
                            flow_results.append({
                                "experiment": exp_id,
                                "source": src,
                                "target": tgt,
                                "seed": seed,
                                "attack_type": atype,
                                "budget": int(budget),
                                "target_row_index": int(idx_row),
                                "attempted": attempted,
                                "valid": int(res["valid"]),
                                "invalid": int(res["invalid"]),
                                "modified_is_valid": bool(res["valid"] > 0),
                                "deployed_queries": int(res["queries"]),
                                "surrogate_training_rows": int(surrogate_training_rows),
                                "surrogate_training_time_s": float(surrogate_training_time_s),
                                "success": bool(res["success"]),
                                "flagged_inspect": bool(res["flagged_inspect"]),
                                "original_features": json.dumps(
                                    {k: (None if pd.isna(v) else v.item() if hasattr(v, "item") else v)
                                     for k, v in x0.items()}
                                ),
                                "modified_features": feature_log(res["x"]),
                                "raw_modified_features": json.dumps(
                                    {k: (None if pd.isna(v) else v.item() if hasattr(v, "item") else v)
                                     for k, v in res["x"].items()}
                                ),
                                "data_mode": "synthetic" if exp_cfg.get("_synthetic") else "real",
                            })

                        denom = max(n_atk_flows, 1)
                        tot_cand = max(total_valid + total_invalid, 1)
                        # mean_queries counts only deployed-model queries per flow;
                        # Source-only surrogate training rows and time are separate from target queries.
                        mean_queries = float(total_q / denom)
                        if mean_queries > budget:
                            raise RuntimeError(
                                f"{atype} attack exceeded query budget {budget}: "
                                f"mean deployed queries per flow={mean_queries:.3f}"
                            )
                        row = {
                                "experiment": exp_id,
                                "source": src,
                                "target": tgt,
                                "seed": seed,
                                "attack_type": atype,
                                "budget": int(budget),
                                "n_flows": int(n_atk_flows),
                                "evasion_rate_valid": float(n_succ / denom),
                                "inspect_rate": float(n_flagged_ins / denom),
                                "valid_perturbation_rate": float(total_valid / tot_cand),
                                "valid_count": int(total_valid),
                                "invalid_count": int(total_invalid),
                                "attempted_count": int(total_attempted),
                                "max_attempts": max(
                                    (int(flow["attempted"]) for flow in flow_results),
                                    default=0,
                                ),
                                "mean_attempts": float(total_attempted / denom),
                                "surrogate_training_rows": surrogate_training_rows,
                                "surrogate_training_time_s": surrogate_training_time_s,
                                "total_queries": int(total_q),
                                "query_budget_scope": "per_flow_deployed_model",
                                "mean_queries": mean_queries,
                                "max_queries": int(max_queries),
                                "mean_perturbation_magnitude": (
                                    float(np.mean(perturbation_distances))
                                    if perturbation_distances else 0.0
                                ),
                                "data_mode": "synthetic" if exp_cfg.get("_synthetic") else "real",
                            }
                        if len(flow_results) != n_atk_flows:
                            raise RuntimeError(
                                f"Incomplete attack config: {len(flow_results)} of "
                                f"{n_atk_flows} flows completed."
                            )
                        attack_rows.append(row)
                        attack_flow_rows.extend(flow_results)
                        attack_ckpt.save_checkpoint(
                            exp_id, seed, atype, int(budget),
                            {
                                "attempted": total_attempted,
                                "valid": total_valid,
                                "invalid": total_invalid,
                                "deployed_queries": total_q,
                                "surrogate_training_rows": surrogate_training_rows,
                            },
                            model_hash,
                            feature_hash,
                            n_atk_flows,
                            len(flow_results),
                            status="completed",
                            config_hash=config_hash,
                            result_row=row,
                            flow_results=flow_results,
                        )
            if collected_adv_pairs:
                adv_valid_raw = pd.concat(
                    [pair[0] for pair in collected_adv_pairs.values()],
                    ignore_index=True,
                )
                adv_clean_raw = pd.concat(
                    [pair[1] for pair in collected_adv_pairs.values()],
                    ignore_index=True,
                )
            else:
                adv_clean_raw = None
        else:
            adv_clean_raw = None
    else:
        adv_clean_raw = None

    if stages & {"attacks", "all"}:
        robustness_config = exp_cfg.get("robustness", {})
        pair_count = int(robustness_config.get("n_pairs", 200))
        attempts_per_pair = int(robustness_config.get("max_attempts_per_pair", 25))
        noise_scale = float(robustness_config.get("noise_scale", 0.05))
        if pair_count <= 0 or pair_count % 2:
            raise ValueError("Robustness n_pairs must be a positive even number.")
        if attempts_per_pair <= 0 or not 0 < noise_scale <= 0.1:
            raise ValueError("Invalid mild-noise robustness configuration.")
        ctrl = active_controllable(src_bundle["s_train"].raw.columns)
        if not ctrl:
            raise RuntimeError("No controllable features are available for robustness evaluation.")
        bounds = bounds_from_source(src_bundle["s_train"].raw, ctrl)
        rng = np.random.default_rng(seed + 2718)
        selected = []
        for label in (0, 1):
            candidates = np.flatnonzero(t_test.y == label)
            per_class = pair_count // 2
            if len(candidates) < per_class:
                raise RuntimeError(
                    f"{exp_id} seed={seed} requires {per_class} target rows of label {label} "
                    "for paired robustness evaluation."
                )
            selected.extend(rng.choice(candidates, per_class, replace=False).tolist())
        rng.shuffle(selected)
        degraded_rows = []
        matched_indices = []
        invalid_attempts = 0
        for target_index in selected:
            clean_row = t_test.raw.iloc[target_index]
            for _ in range(attempts_per_pair):
                candidate = recompute_derived(
                    perturb(clean_row, ctrl, bounds, noise_scale, rng).to_frame().T
                )
                candidate.attrs = {}
                if is_valid_flow(system.val, candidate):
                    degraded_rows.append(candidate.iloc[0].copy())
                    matched_indices.append(target_index)
                    break
                invalid_attempts += 1
        degraded_predictions = np.array([], dtype=int)
        if degraded_rows:
            degraded_frame = pd.DataFrame(degraded_rows, columns=t_test.raw.columns)
            degraded_frame.attrs = {}
            degraded_X = system.pre.transform(degraded_frame)
            degraded_predictions = (
                system.clf.predict_proba(degraded_X)[:, 1] >= system.cfg.threshold
            ).astype(int)
        matched = len(matched_indices)
        clean_predictions = dec["label"][matched_indices]
        matched_labels = t_test.y[matched_indices]
        metrics = (
            paired_robustness_metrics(
                clean_predictions, degraded_predictions, matched_labels
            )
            if matched
            else {
                "balanced_accuracy_loss": float("nan"),
                "balanced_accuracy_loss_ci95_upper": float("nan"),
                "attack_recall_loss": float("nan"),
                "attack_recall_loss_ci95_upper": float("nan"),
                "fpr_increase": float("nan"),
                "fpr_increase_ci95_upper": float("nan"),
                "prediction_consistency": float("nan"),
            }
        )
        matched_ids_hash = hashlib.sha256(
            np.asarray(matched_indices, dtype=np.int64).tobytes()
        ).hexdigest()
        robustness_quality_rows.append({
            "experiment": exp_id,
            "source": src,
            "target": tgt,
            "seed": seed,
            "condition": "small_noise",
            "noise_scale": noise_scale,
            "matched_pairs": matched,
            "paired": matched == len(matched_indices) and matched == pair_count,
            "valid_only": matched == pair_count,
            "invalid_attempts": invalid_attempts,
            "matched_target_indices_sha256": matched_ids_hash,
            **metrics,
            "balanced_loss": metrics["balanced_accuracy_loss"],
            "balanced_loss_ci95_upper": metrics["balanced_accuracy_loss_ci95_upper"],
            "recall_loss": metrics["attack_recall_loss"],
            "recall_loss_ci95_upper": metrics["attack_recall_loss_ci95_upper"],
            "fpr_gain": metrics["fpr_increase"],
            "fpr_gain_ci95_upper": metrics["fpr_increase_ci95_upper"],
        })

    xai_rel_rows, xai_pair_rows, xai_lat_rows, xai_latency_flow_rows = evaluate_explanations(
        exp_id, src, tgt, src_bundle, t_test, seed, exp_cfg, stages,
        adv_valid_raw, adv_clean_raw, collected_adv_pairs if adv_valid_raw is not None else {},
        attack_flow_rows,
    )

    ensure_dir("results/reports")
    passed = leakage_report(f"results/reports/{exp_id}_s{seed}_leakage_audit.json")
    if not passed:
        raise RuntimeError(f"Leakage audit failed for {exp_id} seed={seed}")

    return {
        "main_row": main_row,
        "ablation_rows": ablation_rows,
        "risk_rows": risk_rows,
        "selective_rows": selective_rows,
        "acceptance_masks": masks,
        "attack_rows": attack_rows,
        "attack_flow_rows": attack_flow_rows,
        "robustness_quality_rows": robustness_quality_rows,
        "xai_latency_flow_rows": xai_latency_flow_rows,
        "xai_rel_rows": xai_rel_rows,
        "xai_pair_rows": xai_pair_rows,
        "xai_lat_rows": xai_lat_rows,
    }


def evaluate_explanations(exp_id, src, tgt, src_bundle, t_test, seed, exp_cfg, stages,
                          adv_valid_raw=None, adv_clean_raw=None, collected_adv_pairs=None,
                          attack_flow_rows=None):
    """Measure explanations on a frozen system, independently of model training."""
    from sklearn.base import clone
    from src.explainability.reliability import (
        explanation_reliability_by_correctness,
        model_randomisation_cosine,
        numerical_additivity,
    )

    system = src_bundle["system"]
    xai_latency_flow_rows = []
    xai_rel_rows = []
    xai_pair_rows = []
    xai_lat_rows = []
    if stages & {"xai", "all"}:
        try:
            xcfg = exp_cfg.get("xai", {})
            n_eval = int(xcfg.get("n_eval_flows", 500))
            if n_eval < 100:
                raise RuntimeError(
                    f"Gap 5/6 require a configured target sample count of at least 100; "
                    f"configured {n_eval}."
                )
            if len(t_test.X) < n_eval:
                raise RuntimeError(
                    f"Gap 5/6 require exactly {n_eval} target samples; "
                    f"only {len(t_test.X)} are available."
                )
            rng_x = np.random.default_rng(seed)
            sub_idx = rng_x.choice(len(t_test.X), n_eval, replace=False)

            shap_exp = RFShap(
                system.clf,
                src_bundle["s_train"].X,
                max_bg=int(xcfg.get("background", 200)),
                seed=seed,
            )
            randomized_clf = clone(system.clf)
            shuffled_labels = np.asarray(src_bundle["s_train"].y).copy()
            np.random.default_rng(seed + 1009).shuffle(shuffled_labels)
            randomized_clf.fit(src_bundle["s_train"].X, shuffled_labels)
            randomized_shap = RFShap(
                randomized_clf,
                shap_exp.bg,
                max_bg=len(shap_exp.bg),
                seed=seed,
            )
            # Deduplicate identical inputs only in offline reliability batches.
            # Per-flow latency below always calls the explainer afresh.
            def attribute(rows):
                unique, inverse = np.unique(rows, axis=0, return_inverse=True)
                chunks = []
                for start in range(0, len(unique), 128):
                    chunks.append(shap_exp.phi(unique[start:start + 128]))
                    print(f"{exp_id} s{seed} SHAP {start + len(chunks[-1])}/{len(unique)}", flush=True)
                return np.concatenate(chunks)[inverse.reshape(-1)]

            bg_mean = shap_exp.bg.mean(axis=0)
            k_top = int(xcfg.get("top_k", 5))
            from src.explainability.shap_conditions import CONDITION_NAMES, MIN_PAIRS
            from src.explainability.shap_pairing import shap_config_hash
            from joblib import hash as joblib_hash

            model_hash_xai = src_bundle.get("lineage", {}).get("model_hash") or hashlib.sha256(
                joblib_hash(system.clf).encode("utf-8")
            ).hexdigest()
            feature_names = list(t_test.raw.columns)
            from src.attacks.attack_checkpoint import hash_features
            feature_hash_xai = hash_features(
                feature_names,
                Path(__file__).resolve().parents[1] / "configs" / "feature_mapping.yaml",
            )
            shap_hash = shap_config_hash(
                hashlib.sha256(np.asarray(shap_exp.bg).tobytes()).hexdigest(),
                feature_names,
                int(xcfg.get("background", 200)),
            )

            # Use valid source rows as the clean baseline for perturbation stability.
            source_val_raw = src_bundle["s_val"].raw
            source_v, source_hard = system.val.score(source_val_raw)
            valid_source = (~source_hard) & (source_v == 0.0)
            clean_source_idx = np.flatnonzero(valid_source)[:n_eval]
            raw_clean_src = source_val_raw.iloc[clean_source_idx].reset_index(drop=True)
            if len(raw_clean_src):
                X_clean_src = system.pre.transform(raw_clean_src)
                phi_clean_src = attribute(X_clean_src)
                clean_source_labels = np.asarray(src_bundle["s_val"].y)[clean_source_idx]
                clean_source_predictions = (
                    system.clf.predict_proba(X_clean_src)[:, 1] >= system.cfg.threshold
                ).astype(int)
            else:
                X_clean_src = np.empty((0, len(shap_exp.bg[0])))
                phi_clean_src = np.empty_like(X_clean_src)
                clean_source_labels = np.empty(0, dtype=int)
                clean_source_predictions = np.empty(0, dtype=int)

            # Condition (b) small valid perturbation on matched clean source rows.
            ctrl = active_controllable(raw_clean_src.columns)
            bounds_s = bounds_from_source(src_bundle["s_train"].raw, ctrl)
            clean_noise_raw = []
            noisy_raw = []
            noise_source_ids = []
            noise_invalid_count = 0
            for source_id, (_, clean_row) in zip(clean_source_idx, raw_clean_src.iterrows()):
                for _ in range(25):
                    candidate = recompute_derived(
                        perturb(clean_row, ctrl, bounds_s, 0.05, rng_x).to_frame().T
                    )
                    candidate.attrs = {}
                    if is_valid_flow(system.val, candidate):
                        clean_frame = clean_row.to_frame().T
                        clean_frame.attrs = {}
                        clean_noise_raw.append(clean_frame)
                        noisy_raw.append(candidate)
                        noise_source_ids.append(int(source_id))
                        break
                    noise_invalid_count += 1
            if noisy_raw:
                X_clean_noise = system.pre.transform(
                    pd.concat(clean_noise_raw, ignore_index=True)
                )
                X_noisy = system.pre.transform(pd.concat(noisy_raw, ignore_index=True))
                phi_noisy = attribute(X_noisy)
                # Reuse exactly the same clean source attributions for matched IDs.
                positions = np.searchsorted(clean_source_idx, noise_source_ids)
                if not np.allclose(
                    X_clean_src[positions], X_clean_noise,
                    rtol=1e-6, atol=1e-8, equal_nan=True,
                ):
                    raise ValueError("Clean source pair alignment changed")
                phi_clean_noise = phi_clean_src[positions]
                noise_labels = np.asarray(src_bundle["s_val"].y)[noise_source_ids]
                noise_predictions = (
                    system.clf.predict_proba(X_noisy)[:, 1] >= system.cfg.threshold
                ).astype(int)
            else:
                X_clean_noise = X_noisy = np.empty((0, len(shap_exp.bg[0])))
                phi_noisy = phi_clean_noise = np.empty_like(X_noisy)
                noise_labels = noise_predictions = np.empty(0, dtype=int)

            # Compare target explanations with matched nearest source examples.
            X_tgt_sub = t_test.X[sub_idx]
            raw_tgt_sub = t_test.raw.iloc[sub_idx].reset_index(drop=True)
            phi_tgt = attribute(X_tgt_sub) if len(X_tgt_sub) else np.empty_like(X_tgt_sub)
            from sklearn.neighbors import NearestNeighbors

            nearest_source = NearestNeighbors(n_neighbors=1).fit(src_bundle["s_train"].X)
            source_match_idx = nearest_source.kneighbors(
                X_tgt_sub, return_distance=False
            )[:, 0]
            phi_source_match = (
                attribute(src_bundle["s_train"].X[source_match_idx])
                if len(source_match_idx) else np.empty_like(X_tgt_sub)
            )
            target_labels = np.asarray(t_test.y)[sub_idx]
            target_predictions = (
                system.clf.predict_proba(X_tgt_sub)[:, 1] >= system.cfg.threshold
            ).astype(int)

            cond_map = {
                "clean_source": (
                    X_clean_src, phi_clean_src, phi_clean_src,
                    clean_source_idx.tolist(), clean_source_idx.tolist(),
                    "not_applicable", 0, clean_source_labels, clean_source_predictions,
                ),
                "small_noise": (
                    X_noisy, phi_noisy, phi_clean_noise,
                    noise_source_ids, noise_source_ids, "valid",
                    noise_invalid_count, noise_labels, noise_predictions,
                ),
                "cross_benchmark": (
                    X_tgt_sub, phi_tgt, phi_source_match,
                    sub_idx.tolist(), source_match_idx.tolist(), "not_applicable",
                    0, target_labels, target_predictions,
                ),
            }
            if adv_valid_raw is not None and adv_clean_raw is not None:
                X_adv = system.pre.transform(adv_valid_raw)
                phi_adv = shap_exp.phi(X_adv)
                X_adv_clean = system.pre.transform(adv_clean_raw)
                phi_adv_clean = shap_exp.phi(X_adv_clean)
                adv_source_ids = [int(key[0]) for key in collected_adv_pairs]
                adversarial_labels = np.asarray(t_test.y)[adv_source_ids]
                adversarial_predictions = (
                    system.clf.predict_proba(X_adv)[:, 1] >= system.cfg.threshold
                ).astype(int)
                adversarial_invalid_count = sum(
                    int(flow.get("invalid", 0)) for flow in attack_flow_rows
                )
                cond_map["valid_adversarial"] = (
                    X_adv, phi_adv, phi_adv_clean,
                    adv_source_ids, adv_source_ids, "valid",
                    adversarial_invalid_count, adversarial_labels, adversarial_predictions,
                )
            else:
                empty_X = np.empty((0, len(shap_exp.bg[0])))
                cond_map["valid_adversarial"] = (
                    empty_X, np.empty_like(empty_X), np.empty_like(empty_X),
                    [], [], "valid", 0, np.empty(0, dtype=int), np.empty(0, dtype=int),
                )

            for cond in CONDITION_NAMES:
                if cond == "valid_adversarial" and not stages.intersection({"all", "attacks"}):
                    continue
                (
                    Xc, phic, phi_ref, original_ids, modified_ids,
                    validity, invalid_pair_count, actual_labels, predicted_labels,
                ) = cond_map[cond]
                n_aligned = min(
                    len(Xc), len(phic), len(phi_ref),
                    len(original_ids), len(modified_ids),
                )
                valid_pair_mask = (
                    np.isfinite(Xc[:n_aligned]).all(axis=1)
                    & np.isfinite(phic[:n_aligned]).all(axis=1)
                    & np.isfinite(phi_ref[:n_aligned]).all(axis=1)
                ) if n_aligned else np.zeros(0, dtype=bool)
                usable_count = int(valid_pair_mask.sum())
                X_valid = Xc[:n_aligned][valid_pair_mask]
                phi_valid = phic[:n_aligned][valid_pair_mask]
                phi_ref_valid = phi_ref[:n_aligned][valid_pair_mask]
                if usable_count:
                    fid = deletion_fidelity(
                        system.clf, X_valid, phi_valid, bg_mean,
                        k=min(3, X_valid.shape[1]), seed=seed,
                    )
                    stab = stability(phi_ref_valid, phi_valid, k=k_top)
                    cons = consistency(
                        X_valid, phi_valid,
                        n_neighbors=min(5, max(len(X_valid) - 1, 1)),
                    )
                    expected_value = np.asarray(shap_exp.exp.expected_value, dtype=float)
                    base_value = float(expected_value[-1] if expected_value.ndim else expected_value)
                    probabilities = system.clf.predict_proba(X_valid)[:, 1]
                    additivity = numerical_additivity(
                        probabilities,
                        np.full(usable_count, base_value),
                        phi_valid,
                    )
                    random_count = min(500, usable_count)
                    randomized_values = randomized_shap.phi(X_valid[:random_count])
                    randomisation = model_randomisation_cosine(
                        phi_valid[:random_count], randomized_values
                    )
                    correct = (
                        actual_labels[:n_aligned][valid_pair_mask]
                        == predicted_labels[:n_aligned][valid_pair_mask]
                    )
                    dot = np.einsum("ij,ij->i", phi_ref_valid, phi_valid)
                    norms = np.linalg.norm(phi_ref_valid, axis=1) * np.linalg.norm(phi_valid, axis=1)
                    reliability_score = np.divide(
                        dot, norms, out=np.zeros_like(dot), where=norms > 0
                    )
                    correctness = explanation_reliability_by_correctness(
                        correct, reliability_score
                    )
                else:
                    fid = {
                        "fidelity_gap": float("nan"),
                        "top_drop": float("nan"),
                        "random_drop": float("nan"),
                    }
                    stab = {
                        "overlap": float("nan"),
                        "cosine": float("nan"),
                        "spearman": float("nan"),
                    }
                    cons = float("nan")
                    additivity = {
                        "additivity_rmse": float("nan"),
                        "additivity_max_error": float("nan"),
                    }
                    randomisation = {"model_randomisation_cosine": float("nan")}
                    correctness = {"correct_mean": float("nan"), "incorrect_mean": float("nan")}
                xai_rel_rows.append(
                    {
                        "experiment": exp_id,
                        "source": src,
                        "target": tgt,
                        "seed": seed,
                        "condition": cond,
                        "model_hash": model_hash_xai,
                        "feature_mapping_hash": feature_hash_xai,
                        "shap_config_hash": shap_hash,
                        "condition_status": (
                            "complete" if usable_count >= MIN_PAIRS else "insufficient_samples"
                        ),
                        "n_samples": int(len(Xc)),
                        "n_matched_pairs": usable_count,
                        "invalid_pair_count": int(invalid_pair_count),
                        "fidelity_gap": fid["fidelity_gap"],
                        "top_drop": fid["top_drop"],
                        "random_drop": fid["random_drop"],
                        "stability_overlap": stab["overlap"],
                        "stability_cosine": stab["cosine"],
                        "stability_spearman": stab["spearman"],
                        "consistency_cosine": cons,
                        **additivity,
                        **randomisation,
                        **correctness,
                    }
                )
                for pair_index in np.flatnonzero(valid_pair_mask):
                    original_id = int(original_ids[pair_index])
                    modified_id = int(modified_ids[pair_index])
                    if cond in {"small_noise", "valid_adversarial"}:
                        modified_id = int((seed * 1_000_000) + pair_index)
                    pair_id = hashlib.sha256(
                        f"{exp_id}|{seed}|{cond}|{original_id}|{modified_id}|{pair_index}".encode()
                    ).hexdigest()[:16]
                    xai_pair_rows.append({
                        "experiment": exp_id,
                        "seed": seed,
                        "condition": cond,
                        "pair_id": pair_id,
                        "original_sample_id": original_id,
                        "modified_sample_id": modified_id,
                        "validity_status": validity,
                        "model_hash": model_hash_xai,
                        "feature_mapping_hash": feature_hash_xai,
                        "shap_config_hash": shap_hash,
                        "data_mode": "synthetic" if exp_cfg.get("_synthetic") else "real",
                    })

            strat = compare_strategies(
                system, shap_exp, raw_tgt_sub, X_tgt_sub, system.cfg.tau_e,
                seed=seed, experiment=exp_id,
                sample_ids=[int(index) for index in sub_idx],
            )
            xai_latency_flow_rows.extend(strat["flow_rows"])
            for sname in ("always_on", "risk_triggered", "event_triggered"):
                xai_lat_rows.append(
                    {
                        "experiment": exp_id,
                        "source": src,
                        "target": tgt,
                        "seed": seed,
                        "strategy": sname,
                        **strat[sname],
                        "inspect_captured_by_risk_trigger": strat["inspect_captured_by_risk_trigger"],
                        "speedup_vs_always_on": strat["speedup_vs_always_on"],
                    }
                )
        except ImportError as exc:
            raise RuntimeError(
                "SHAP reliability and latency evidence requires SHAP dependencies."
            ) from exc

    return xai_rel_rows, xai_pair_rows, xai_lat_rows, xai_latency_flow_rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Run a single cross-benchmark pair.")
    ap.add_argument("--exp", default="E1", choices=list(EXPERIMENTS.keys()))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--stage", default="all")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--synthetic-rows", type=int, default=2000)
    ap.add_argument("--feature-set", choices=["legacy", "extended"])
    args = ap.parse_args()

    feature_set = args.feature_set or (
        "extended" if args.exp == "E1-FE2" else "legacy"
    )
    if args.exp == "E1-FE2" and feature_set != "extended":
        ap.error("E1-FE2 requires --feature-set extended.")
    set_seed(args.seed)
    reset_audit()
    exp_cfg = load_yaml("configs/experiment_config.yaml")
    if args.exp in {"E1", "E1-FE2"}:
        exp_cfg = dict(exp_cfg)
        exp_cfg["test_size_within"] = 0.0
        exp_cfg["risk"] = {
            **exp_cfg.get("risk", {}),
            "shift_validation": False,
        }
    ds_cfg = load_yaml("configs/dataset_config.yaml")
    model_cfg = load_yaml("configs/model_config.yaml")
    mp = load_mapping("configs/feature_mapping.yaml")

    src, tgt = EXPERIMENTS[args.exp]
    archive_members = {}
    if src == "unsw":
        archive_members[src] = ds_cfg["datasets"][src].get(
            "source_archive_members", ds_cfg["datasets"][src].get("archive_members")
        )
    if tgt == "unsw":
        archive_members[tgt] = ds_cfg["datasets"][tgt].get(
            "target_archive_members", ds_cfg["datasets"][tgt].get("archive_members")
        )
    data = load_harmonised_data(
        [src, tgt],
        exp_cfg,
        ds_cfg,
        mp,
        synthetic=args.synthetic,
        synthetic_rows=args.synthetic_rows,
        seed=args.seed,
        feature_set=feature_set,
        archive_members_by_dataset=archive_members,
    )
    Xs, ys, cats_s = data[src]
    Xt, yt, _ = data[tgt]
    rf_params = (
        baseline_rf_parameters(required=args.exp == "E1-FE2")
        if args.exp in {"E1", "E1-FE2"}
        else None
    )
    bundle = prepare_source_system(
        src,
        Xs,
        ys,
        cats_s,
        args.seed,
        exp_cfg,
        model_cfg,
        rf_params_override=rf_params,
        artifact_tag=f"{args.exp}_{src}",
    )
    res = evaluate_target_pair(args.exp, src, tgt, bundle, Xt, yt, args.seed, exp_cfg, {args.stage})
    save_json(res["main_row"], f"results/runs/{args.exp}_s{args.seed}_summary.json")
    save_json(
        {
            "experiment": args.exp,
            "source": src,
            "target": tgt,
            "seed": args.seed,
            "feature_set": feature_set,
            "features": list(Xs.columns),
            "source_archive_members": archive_members.get(
                src, ds_cfg["datasets"][src].get("archive_members")
            ),
            "target_archive_members": archive_members.get(
                tgt, ds_cfg["datasets"][tgt].get("archive_members")
            ),
            "source_fpr_cap": exp_cfg.get("source_fpr_cap"),
        },
        f"results/runs/{args.exp}_s{args.seed}_meta.json",
    )
    print(f"[{args.exp} seed={args.seed}] Macro-F1={res['main_row']['macro_f1']:.3f}, "
          f"SelRisk={res['main_row']['selective_risk']:.3f}, Cov={res['main_row']['coverage']:.3f}")


if __name__ == "__main__":
    main()
