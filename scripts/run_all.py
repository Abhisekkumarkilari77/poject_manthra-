"""Run reproducible source-to-target experiments with pair-specific feature spaces."""

import argparse
import json
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.run_pair import (
    EXPERIMENTS,
    baseline_rf_parameters,
    evaluate_target_pair,
    load_harmonised_data,
    prepare_source_system,
)
from src.data.feature_mapping import (
    compat_report,
    harmonised_feature_columns,
    load_mapping,
    resolve_common_features,
)
from src.utils.io import ensure_dir, load_yaml, save_json
from src.utils.leakage import reset_audit
from src.utils.seed import set_seed


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Extended QACS-IDS pipeline stages.")
    ap.add_argument(
        "--stage",
        default="all",
        choices=["baselines", "cross_benchmark", "risk_engine", "attacks", "xai", "all"],
    )
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--synthetic", action="store_true", help="Use synthetic multi-domain data")
    ap.add_argument("--synthetic-rows", type=int, default=2000)
    ap.add_argument("--tune", action="store_true", help="Run RF randomized tuning on source_val")
    ap.add_argument(
        "--threshold-objective",
        choices=["macro_f1", "attack_recall"],
        default="macro_f1",
        help="Select the operating threshold using source-validation Macro-F1 or attack recall under the FPR cap.",
    )
    ap.add_argument("--feature-set", choices=["legacy", "extended"])
    ap.add_argument(
        "--experiment",
        choices=sorted(EXPERIMENTS),
        help="Run only one source-to-target pair, e.g. E1 (CIC -> UNSW).",
    )
    args = ap.parse_args()

    feature_set = args.feature_set or (
        "extended" if args.experiment == "E1-FE2" else "legacy"
    )
    if args.experiment == "E1-FE2" and feature_set != "extended":
        ap.error("E1-FE2 requires --feature-set extended.")
    if args.experiment == "E1-FE2" and args.tune:
        ap.error("E1-FE2 reuses the frozen baseline hyperparameters; omit --tune.")

    exp_cfg = load_yaml("configs/experiment_config.yaml")
    exp_cfg["threshold_objective"] = args.threshold_objective
    run_cfg = exp_cfg
    if args.experiment:
        run_cfg = dict(exp_cfg)
        run_cfg["test_size_within"] = 0.0
        run_cfg["risk"] = {**exp_cfg.get("risk", {}), "shift_validation": False}
    ds_cfg = load_yaml("configs/dataset_config.yaml")
    model_cfg = load_yaml("configs/model_config.yaml")
    mp = load_mapping("configs/feature_mapping.yaml")

    ensure_dir("results/tables")
    ensure_dir("results/graphs")
    ensure_dir("results/reports")
    ensure_dir("results/runs")

    seeds = exp_cfg["seeds"][: args.seeds]
    stages = {args.stage}

    all_baselines = []
    all_main = []
    all_ablations = []
    all_selective = []
    all_attacks = []
    all_xai_rel = []
    all_xai_lat = []

    experiments = {
        exp_id: pair
        for exp_id, pair in EXPERIMENTS.items()
        if (
            args.experiment == exp_id
            or (args.experiment is None and exp_id != "E1-FE2")
        )
    }
    pair_domains = {}
    pair_base_features = {}
    features_by_dataset = {}
    dataset_aliases = {}
    archive_members_by_dataset = {}
    for exp_id, (src, tgt) in experiments.items():
        src_key = "unsw_train" if src == "unsw" else src
        tgt_key = "unsw_test" if tgt == "unsw" else tgt
        pair_domains[exp_id] = (src_key, tgt_key)
        pair_features = resolve_common_features(
            mp, [src, tgt], allow_unverified=args.synthetic
        )
        pair_base_features[exp_id] = pair_features
        for key in (src_key, tgt_key):
            dataset_aliases[key] = "unsw" if key.startswith("unsw_") else key
            features_by_dataset.setdefault(key, [])
            for feature in pair_features:
                if feature not in features_by_dataset[key]:
                    features_by_dataset[key].append(feature)

    datasets = list(dict.fromkeys(key for pair in pair_domains.values() for key in pair))
    for key in datasets:
        if key == "unsw_train":
            archive_members_by_dataset[key] = ds_cfg["datasets"]["unsw"].get(
                "source_archive_members",
                ds_cfg["datasets"]["unsw"].get("archive_members"),
            )
        elif key == "unsw_test":
            archive_members_by_dataset[key] = ds_cfg["datasets"]["unsw"].get(
                "target_archive_members",
                ds_cfg["datasets"]["unsw"].get("archive_members"),
            )
        else:
            archive_members_by_dataset[key] = ds_cfg["datasets"][key].get(
                "archive_members"
            )

    for i, seed in enumerate(seeds):
        set_seed(seed)
        data = load_harmonised_data(
            datasets,
            run_cfg,
            ds_cfg,
            mp,
            synthetic=args.synthetic,
            synthetic_rows=args.synthetic_rows,
            seed=seed,
            feature_set=feature_set,
            features_by_dataset=features_by_dataset,
            archive_members_by_dataset=archive_members_by_dataset,
            dataset_aliases=dataset_aliases,
        )

        # Save compatibility report on first seed
        if i == 0:
            harm_only = {k: v[0] for k, v in data.items()}
            num_feats = [c for c in next(iter(harm_only.values())).columns if c != "protocol"]
            compatibility = compat_report(harm_only, num_feats)
            compatibility.to_csv(
                "results/tables/feature_compatibility.csv", index=False
            )
            compatibility.to_csv(
                "results/tables/domain_shift_report.csv", index=False
            )

        pair_features = {
            exp_id: harmonised_feature_columns(features, feature_set)
            for exp_id, features in pair_base_features.items()
        }
        if i == 0:
            save_json(
                {
                    "feature_set": feature_set,
                    "pair_base_features": pair_base_features,
                    "pair_model_features": pair_features,
                    "domain_roles": {
                        "unsw_train": "UNSW-NB15 official training-set member",
                        "unsw_test": "UNSW-NB15 official testing-set member",
                    },
                    "archive_members_by_dataset": archive_members_by_dataset,
                    "source_fpr_cap": exp_cfg.get("source_fpr_cap"),
                },
                "results/runs/pair_feature_plan.json",
            )

        # Fit a separate source-only model for each pair's verified feature space.
        source_bundles = {}
        for exp_id, (src, _) in experiments.items():
            src_key, _ = pair_domains[exp_id]
            reset_audit()
            Xs, ys, cats_s = data[src_key]
            Xs = Xs.loc[:, pair_features[exp_id]].copy()
            Xs.attrs["source_groups"] = pd.util.hash_pandas_object(
                Xs, index=False
            ).to_numpy()
            Xs.attrs["source_member_counts"] = data[src_key][0].attrs.get(
                "source_member_counts", {}
            )
            bundle = prepare_source_system(
                src,
                Xs,
                ys,
                cats_s,
                seed=seed,
                exp_cfg=run_cfg,
                model_cfg=model_cfg,
                run_baselines=bool(stages & {"baselines", "all"}),
                tune=args.tune,
                save_models=True,
                processed_root=ds_cfg["processed_root"],
                artifact_tag=f"{exp_id}_{src}",
                rf_params_override=(
                    baseline_rf_parameters(required=exp_id == "E1-FE2")
                    if exp_id in {"E1", "E1-FE2"} and src == "cic"
                    else None
                ),
            )
            source_bundles[exp_id] = bundle
            all_baselines.extend(bundle["baseline_rows"])
            if bundle["within_summary"] is not None:
                all_main.append(bundle["within_summary"])

        # Evaluate E1-E6 cross-benchmark pairs
        for exp_id, (src, tgt) in experiments.items():
            _, tgt_key = pair_domains[exp_id]
            Xt, yt, _ = data[tgt_key]
            Xt_selected = Xt.loc[:, pair_features[exp_id]].copy()
            Xt_selected.attrs["source_member_counts"] = Xt.attrs.get(
                "source_member_counts", {}
            )
            res = evaluate_target_pair(
                exp_id,
                src,
                tgt,
                source_bundles[exp_id],
                Xt_selected,
                yt,
                seed=seed,
                exp_cfg=run_cfg,
                stages=stages,
                make_plots=(i == 0),
                attack_categories=data[tgt_key][2],
            )
            all_main.append(res["main_row"])
            all_ablations.extend(res["ablation_rows"])
            all_selective.extend(res["selective_rows"])
            all_attacks.extend(res["attack_rows"])
            all_xai_rel.extend(res["xai_rel_rows"])
            all_xai_lat.extend(res["xai_lat_rows"])

    if all_baselines:
        bdf = pd.DataFrame(all_baselines)
        for src, grp in bdf.groupby("source"):
            grp.to_csv(f"results/tables/baselines_{src}.csv", index=False)
        bdf.to_csv("results/tables/baselines_all.csv", index=False)

    if all_main:
        main_path = Path("results/tables/main_results.csv")
        new_main = pd.DataFrame(all_main)
        if args.experiment and main_path.is_file():
            previous_main = pd.read_csv(main_path)
            replaced_keys = set(
                zip(new_main["experiment"].astype(str), new_main["seed"].astype(int))
            )
            previous_keys = list(
                zip(
                    previous_main["experiment"].astype(str),
                    previous_main["seed"].astype(int),
                )
            )
            keep_rows = [
                key not in replaced_keys for key in previous_keys
            ]
            new_main = pd.concat(
                [previous_main.loc[keep_rows], new_main], ignore_index=True
            )
        if args.experiment == "E1-FE2":
            baseline_metrics = json.loads(
                Path("experiments/E1_baseline_v2/metrics.json").read_text(
                    encoding="utf-8"
                )
            )["reported_metrics"]
            if not (
                (new_main["experiment"] == "E1")
                & (new_main["seed"] == baseline_metrics["seed"])
            ).any():
                new_main = pd.concat(
                    [new_main, pd.DataFrame([baseline_metrics])], ignore_index=True
                )
        new_main.to_csv(main_path, index=False)
        if args.experiment == "E1-FE2":
            baseline_dir = Path("experiments/E1_baseline_v2")
            baseline_details = json.loads(
                (baseline_dir / "run_details.json").read_text(encoding="utf-8")
            )
            ablation_rows = [
                {
                    **baseline_metrics,
                    "experiment": "E1-FE1",
                    "feature_set": "legacy",
                    "feature_count": len(baseline_details["features"]),
                }
            ]
            for row in all_main:
                if row.get("experiment") == "E1-FE2":
                    ablation_rows.append(
                        {
                            **row,
                            "feature_set": "extended",
                            "feature_count": len(
                                source_bundles["E1-FE2"]["s_train"].raw.columns
                            ),
                        }
                    )
            pd.DataFrame(ablation_rows).to_csv(
                "results/tables/feature_ablation.csv", index=False
            )
    if all_ablations:
        pd.DataFrame(all_ablations).to_csv("results/tables/ablation_results.csv", index=False)
    if all_selective:
        pd.DataFrame(all_selective).to_csv("results/tables/selective_results.csv", index=False)
    if all_attacks:
        pd.DataFrame(all_attacks).to_csv("results/tables/attack_results.csv", index=False)
    if all_xai_rel:
        pd.DataFrame(all_xai_rel).to_csv("results/tables/shap_reliability.csv", index=False)
    if all_xai_lat:
        pd.DataFrame(all_xai_lat).to_csv("results/tables/xai_latency.csv", index=False)

    save_json(
        {
            "synthetic": args.synthetic,
            "seeds": seeds,
            "stages": list(stages),
            "experiments": list(experiments),
            "feature_set": feature_set,
            "pair_base_features": pair_base_features,
            "pair_model_features": {
                exp_id: harmonised_feature_columns(features, feature_set)
                for exp_id, features in pair_base_features.items()
            },
            "dataset_roles": {
                "unsw_train": "official training-set member",
                "unsw_test": "official testing-set member",
            },
            "archive_members_by_dataset": archive_members_by_dataset,
            "source_fpr_cap": exp_cfg.get("source_fpr_cap"),
            "threshold_objective": exp_cfg.get("threshold_objective", "macro_f1"),
            "baseline_hyperparameters_reused": args.experiment == "E1-FE2",
        },
        "results/runs/last_run_meta.json",
    )
    print(
        f"Completed run_all (stage={args.stage}, experiments={list(experiments)}, "
        f"seeds={seeds}, synthetic={args.synthetic})."
    )


if __name__ == "__main__":
    main()
