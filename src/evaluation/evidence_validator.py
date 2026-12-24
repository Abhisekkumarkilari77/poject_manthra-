"""Strict evidence validator for Gaps 4, 5, and 6 (Stage 8).

Checks:
  Gap 4: all 216 attack configurations present, 200 flows each, budgets respected
  Gap 5: all 4 conditions present, matched_pairs >= MIN_PAIRS, no invalid in metrics
  Gap 6: all 3 strategies present, per-flow records exist, P50/P95/P99 computable
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

from src.attacks.query_budget import VALID_BUDGETS
from src.explainability.shap_conditions import MIN_PAIRS, CONDITION_NAMES

SUPPORTED_EXPERIMENTS = ["E1", "E2", "E3", "E4", "E5", "E6"]
FROZEN_SEEDS = [11, 22, 42]
ATTACK_TYPES = ["transfer", "score", "label"]
REQUIRED_STRATEGIES = ["always_on", "risk_triggered", "event_triggered"]
REQUIRED_FLOWS = 200


class ValidationError(Exception):
    pass


def validate_gap4(attack_csv: Path, flow_csv: Path) -> list[str]:
    """Return list of issues found in attack_results.csv."""
    issues = []
    if not attack_csv.exists():
        return [f"MISSING: {attack_csv}"]
    if not flow_csv.exists():
        return [f"MISSING: {flow_csv}"]

    df = pd.read_csv(attack_csv)
    required_cols = {
        "experiment", "seed", "attack_type", "budget",
        "n_flows", "evasion_rate_valid", "valid_count",
        "invalid_count", "mean_queries", "max_queries", "attempted_count",
        "total_queries", "max_attempts", "data_mode",
    }
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        issues.append(f"Gap4: missing columns {missing_cols}")
        return issues

    # Check all 72 configurations
    for exp in SUPPORTED_EXPERIMENTS:
        for seed in FROZEN_SEEDS:
            for atype in ATTACK_TYPES:
                for budget in VALID_BUDGETS:
                    rows = df[
                        (df["experiment"] == exp) &
                        (df["seed"] == seed) &
                        (df["attack_type"] == atype) &
                        (df["budget"] == budget)
                    ]
                    key = f"{exp}/seed={seed}/{atype}/Q{budget}"
                    if len(rows) == 0:
                        issues.append(f"Gap4: missing config {key}")
                        continue
                    if len(rows) != 1:
                        issues.append(f"Gap4: duplicate aggregate rows for {key}")
                    row = rows.iloc[0]
                    if row.get("n_flows", 0) != REQUIRED_FLOWS:
                        issues.append(
                            f"Gap4: {key} has {row['n_flows']} flows "
                            f"(required exactly {REQUIRED_FLOWS})"
                        )
                    if row.get("mean_queries", 0) > budget:
                        issues.append(
                            f"Gap4: {key} mean_queries={row['mean_queries']:.1f} "
                            f"exceeds budget {budget}"
                        )
                    if row.get("max_queries", 0) > budget:
                        issues.append(f"Gap4: {key} max_queries exceeds budget {budget}")
                    if row.get("max_attempts", 0) > budget:
                        issues.append(f"Gap4: {key} max_attempts exceeds budget {budget}")
                    if int(row["valid_count"]) + int(row["invalid_count"]) != int(row["attempted_count"]):
                        issues.append(f"Gap4: {key} aggregate attempt accounting is inconsistent")
                    if int(row["total_queries"]) > int(row["attempted_count"]):
                        issues.append(f"Gap4: {key} aggregate deployed queries exceed attempts")
                    if row.get("data_mode") != "real":
                        issues.append(f"Gap4: {key} is not tagged real")

    flow_df = pd.read_csv(flow_csv)
    if "modified_features" in flow_df:
        from src.evaluation.cohort_evidence import identity_errors
        mismatched = identity_errors(flow_df)
        if mismatched:
            issues.append(f"Gap4: {mismatched} inconsistent feature records")
    required_flow_cols = {
        "experiment", "seed", "attack_type", "budget", "target_row_index",
        "attempted", "valid", "invalid", "deployed_queries", "modified_is_valid",
        "data_mode", "success", "modified_features",
    }
    missing_flow = required_flow_cols - set(flow_df.columns)
    if missing_flow:
        issues.append(f"Gap4: per-flow evidence missing columns {missing_flow}")
        return issues
    for (exp, seed, atype, budget), group in flow_df.groupby(
        ["experiment", "seed", "attack_type", "budget"]
    ):
        key = f"{exp}/seed={seed}/{atype}/Q{budget}"
        if len(group) != REQUIRED_FLOWS:
            issues.append(f"Gap4: {key} has {len(group)} per-flow rows, expected 200")
        if group["target_row_index"].nunique() != REQUIRED_FLOWS:
            issues.append(f"Gap4: {key} does not contain 200 unique target rows")
        if (group["attempted"] > group["budget"]).any():
            issues.append(f"Gap4: {key} contains a per-flow attempt-budget violation")
        if (group["attempted"] != group["valid"] + group["invalid"]).any():
            issues.append(f"Gap4: {key} contains inconsistent attempt accounting")
        if (group["deployed_queries"] > group["attempted"]).any():
            issues.append(f"Gap4: {key} deployed queries exceed attempts")
        if not (group["modified_is_valid"].astype(bool) == (group["valid"] > 0)).all():
            issues.append(f"Gap4: {key} modified-example validity is inconsistent")
        if not (group["data_mode"].astype(str) == "real").all():
            issues.append(f"Gap4: {key} has non-real per-flow rows")
        aggregate = df[
            (df["experiment"] == exp) & (df["seed"] == seed)
            & (df["attack_type"] == atype) & (df["budget"] == budget)
        ]
        if len(aggregate) == 1:
            row = aggregate.iloc[0]
            if int(group["attempted"].sum()) != int(row["attempted_count"]):
                issues.append(f"Gap4: {key} attempt totals disagree with per-flow records")
            if int(group["valid"].sum()) != int(row["valid_count"]):
                issues.append(f"Gap4: {key} valid totals disagree with per-flow records")
            if int(group["invalid"].sum()) != int(row["invalid_count"]):
                issues.append(f"Gap4: {key} invalid totals disagree with per-flow records")
            if int(group["deployed_queries"].sum()) != int(row["total_queries"]):
                issues.append(f"Gap4: {key} deployed-query totals disagree with per-flow records")
            if int(group["attempted"].max()) != int(row["max_attempts"]):
                issues.append(f"Gap4: {key} maximum attempts disagree with per-flow records")
            if int(group["deployed_queries"].max()) != int(row["max_queries"]):
                issues.append(f"Gap4: {key} maximum queries disagree with per-flow records")
            expected_mean_queries = float(group["deployed_queries"].mean())
            if not math.isclose(
                expected_mean_queries, float(row["mean_queries"]), rel_tol=1e-9, abs_tol=1e-9
            ):
                issues.append(f"Gap4: {key} mean queries disagree with per-flow records")

    # Check blocked experiments absent
    blocked = set(df["experiment"].unique()) - set(SUPPORTED_EXPERIMENTS)
    if blocked:
        issues.append(f"Gap4: blocked experiments in results: {blocked}")
    flow_blocked = set(flow_df["experiment"].unique()) - set(SUPPORTED_EXPERIMENTS)
    if flow_blocked:
        issues.append(f"Gap4: blocked experiments in per-flow results: {flow_blocked}")

    return issues


def validate_gap5(
    shap_csv: Path, condition_csv: Path, pair_manifest_csv: Path
) -> list[str]:
    """Return list of issues found in shap_reliability.csv and shap_condition_counts.csv."""
    issues = []
    if not shap_csv.exists():
        issues.append(f"MISSING: {shap_csv}")
    if not condition_csv.exists():
        issues.append(f"MISSING: {condition_csv}")
    if not pair_manifest_csv.exists():
        issues.append(f"MISSING: {pair_manifest_csv}")
    if issues:
        return issues

    rel_df = pd.read_csv(shap_csv)
    cond_df = pd.read_csv(condition_csv)

    required_rel_cols = {
        "experiment", "seed", "condition",
        "fidelity_gap", "stability_overlap", "stability_cosine",
        "stability_spearman", "consistency_cosine",
    }
    missing = required_rel_cols - set(rel_df.columns)
    if missing:
        issues.append(f"Gap5: shap_reliability.csv missing columns {missing}")

    for exp in SUPPORTED_EXPERIMENTS:
        for seed in FROZEN_SEEDS:
            for cond in CONDITION_NAMES:
                rows = rel_df[
                    (rel_df["experiment"] == exp) &
                    (rel_df["seed"] == seed) &
                    (rel_df["condition"] == cond)
                ]
                key = f"{exp}/seed={seed}/{cond}"
                if len(rows) == 0:
                    issues.append(f"Gap5: missing condition {key}")
                    continue
                if "condition_status" in rows and rows["condition_status"].eq("not_run").any():
                    issues.append(f"Gap5: unmeasured condition {key}")
                    continue
                for col in ["fidelity_gap", "stability_cosine"]:
                    if col in rows.columns and rows[col].isna().all():
                        issues.append(f"Gap5: {key} column {col} is all NaN")

    expected_keys = {
        (exp, seed, condition)
        for exp in SUPPORTED_EXPERIMENTS
        for seed in FROZEN_SEEDS
        for condition in CONDITION_NAMES
    }
    if not {"experiment", "seed", "condition", "matched_pairs", "condition_status"} <= set(cond_df.columns):
        issues.append("Gap5: condition count table is missing required columns")
    else:
        actual_keys = set(zip(cond_df["experiment"], cond_df["seed"], cond_df["condition"]))
        for key in expected_keys - actual_keys:
            issues.append(f"Gap5: missing condition count {key}")
        for _, row in cond_df.iterrows():
            if int(row["matched_pairs"]) < MIN_PAIRS or row["condition_status"] != "complete":
                issues.append(
                    f"Gap5: {row['experiment']}/seed={row['seed']}/"
                    f"{row['condition']} has {row['matched_pairs']} matched pairs "
                    f"(required {MIN_PAIRS})"
                )
    if "data_mode" in rel_df and not (rel_df["data_mode"].astype(str) == "real").all():
        issues.append("Gap5: SHAP table contains non-real evidence")
    pair_df = pd.read_csv(pair_manifest_csv)
    from src.evaluation.cohort_evidence import check_shap_lineage
    try:
        check_shap_lineage(rel_df, pair_df)
    except (ValueError, KeyError) as exc:
        issues.append(f"Gap5: {exc}")
    required_pair_cols = {
        "experiment", "seed", "condition", "pair_id", "validity_status",
        "model_hash", "feature_mapping_hash", "shap_config_hash", "data_mode",
    }
    if not required_pair_cols <= set(pair_df.columns):
        issues.append(f"Gap5: pair manifest missing columns {required_pair_cols - set(pair_df.columns)}")
    else:
        if pair_df["pair_id"].duplicated().any():
            issues.append("Gap5: pair manifest contains duplicate pair IDs")
        for key in expected_keys:
            exp, seed, condition = key
            pairs = pair_df[
                (pair_df["experiment"] == exp)
                & (pair_df["seed"] == seed)
                & (pair_df["condition"] == condition)
            ]
            if len(pairs) < MIN_PAIRS:
                issues.append(
                    f"Gap5: pair manifest has {len(pairs)} usable pairs for "
                    f"{exp}/seed={seed}/{condition}"
                )
            if not (pairs["validity_status"].isin(["valid", "not_applicable"])).all():
                issues.append(f"Gap5: invalid pairs present for {exp}/seed={seed}/{condition}")
        if not (pair_df["data_mode"].astype(str) == "real").all():
            issues.append("Gap5: pair manifest contains non-real evidence")

    return issues


def validate_gap6(latency_csv: Path, flow_csv: Path) -> list[str]:
    """Return list of issues found in xai_latency.csv."""
    issues = []
    if not latency_csv.exists():
        return [f"MISSING: {latency_csv}"]
    if not flow_csv.exists():
        return [f"MISSING: {flow_csv}"]

    df = pd.read_csv(latency_csv)
    required_cols = {
        "experiment", "seed", "strategy",
        "shap_time_s", "pct_explained", "fidelity_gap",
        "latency_p50_ms", "latency_p95_ms", "latency_p99_ms",
        "n_flows", "data_mode", "peak_mem_mb",
        "total_latency_ms_per_flow", "latency_std_ms",
    }
    missing = required_cols - set(df.columns)
    if missing:
        issues.append(f"Gap6: xai_latency.csv missing columns {missing}")
        return issues

    for exp in SUPPORTED_EXPERIMENTS:
        for seed in FROZEN_SEEDS:
            for strategy in REQUIRED_STRATEGIES:
                rows = df[
                    (df["experiment"] == exp) &
                    (df["seed"] == seed) &
                    (df["strategy"] == strategy)
                ]
                key = f"{exp}/seed={seed}/{strategy}"
                if len(rows) == 0:
                    issues.append(f"Gap6: missing strategy {key}")
                    continue
                if len(rows) != 1:
                    issues.append(f"Gap6: duplicate strategy rows for {key}")
                # P95 must be >= P50
                row = rows.iloc[0]
                p50 = row.get("latency_p50_ms", float("nan"))
                p95 = row.get("latency_p95_ms", float("nan"))
                if p95 < p50:
                    issues.append(f"Gap6: {key} P95 ({p95:.2f}) < P50 ({p50:.2f})")
                if row.get("latency_p99_ms", float("nan")) < p95:
                    issues.append(f"Gap6: {key} P99 is lower than P95")
                if row.get("data_mode") != "real":
                    issues.append(f"Gap6: {key} is not tagged real")

    flow_df = pd.read_csv(flow_csv)
    required_flow_cols = {
        "experiment", "seed", "explanation_method", "sample_id",
        "model_inference_ms", "risk_calculation_ms", "shap_computation_ms",
        "total_latency_ms", "peak_memory_mb", "explained", "data_mode",
        "memory_measurement",
    }
    if not required_flow_cols <= set(flow_df.columns):
        issues.append(f"Gap6: per-flow latency file missing columns {required_flow_cols - set(flow_df.columns)}")
        return issues
    for _, row in df.iterrows():
        group = flow_df[
            (flow_df["experiment"] == row["experiment"])
            & (flow_df["seed"] == row["seed"])
            & (flow_df["explanation_method"] == row["strategy"])
        ]
        if len(group) != int(row["n_flows"]):
            issues.append(
                f"Gap6: {row['experiment']}/seed={row['seed']}/{row['strategy']} "
                f"has {len(group)} per-flow records, expected {row['n_flows']}"
            )
        if group["sample_id"].nunique() != len(group):
            issues.append("Gap6: duplicate per-flow sample IDs found")
        if not (group["data_mode"].astype(str) == "real").all():
            issues.append("Gap6: per-flow latency contains non-real evidence")
        component_totals = (
            group["model_inference_ms"]
            + group["risk_calculation_ms"]
            + group["shap_computation_ms"]
        )
        if not (group["total_latency_ms"] - component_totals).abs().le(1e-6).all():
            issues.append(f"Gap6: {row['strategy']} total latency does not equal components")
        for percentile, quantile in (
            ("latency_p50_ms", 0.50),
            ("latency_p95_ms", 0.95),
            ("latency_p99_ms", 0.99),
        ):
            expected = float(group["total_latency_ms"].quantile(quantile))
            if not math.isclose(
                expected, float(row[percentile]), rel_tol=1e-6, abs_tol=1e-6
            ):
                issues.append(
                    f"Gap6: {row['strategy']} {percentile} disagrees with per-flow samples"
                )
        expected_explained = float(group["explained"].astype(bool).mean())
        if not math.isclose(
            expected_explained, float(row["pct_explained"]), rel_tol=1e-6, abs_tol=1e-6
        ):
            issues.append(f"Gap6: {row['strategy']} explained fraction disagrees with flow records")
        expected_peak = float(group["peak_memory_mb"].max())
        if not math.isclose(
            expected_peak, float(row["peak_mem_mb"]), rel_tol=1e-6, abs_tol=1e-6
        ):
            issues.append(f"Gap6: {row['strategy']} peak RSS disagrees with flow records")
        expected_mean = float(group["total_latency_ms"].mean())
        expected_std = float(group["total_latency_ms"].std(ddof=1)) if len(group) > 1 else 0.0
        if not math.isclose(
            expected_mean, float(row["total_latency_ms_per_flow"]),
            rel_tol=1e-6, abs_tol=1e-6,
        ):
            issues.append(f"Gap6: {row['strategy']} mean latency disagrees with flow records")
        if not math.isclose(
            expected_std, float(row["latency_std_ms"]), rel_tol=1e-6, abs_tol=1e-6
        ):
            issues.append(f"Gap6: {row['strategy']} latency standard deviation disagrees with flow records")

    for exp in SUPPORTED_EXPERIMENTS:
        for seed in FROZEN_SEEDS:
            sample_sets = {}
            for strategy in REQUIRED_STRATEGIES:
                sample_sets[strategy] = set(
                    flow_df.loc[
                        (flow_df["experiment"] == exp)
                        & (flow_df["seed"] == seed)
                        & (flow_df["explanation_method"] == strategy),
                        "sample_id",
                    ].tolist()
                )
            nonempty = [ids for ids in sample_sets.values() if ids]
            if nonempty and any(ids != nonempty[0] for ids in nonempty[1:]):
                issues.append(
                    f"Gap6: strategies use different target sample IDs for {exp}/seed={seed}"
                )

    if not (flow_df["memory_measurement"].astype(str) == "sampled_process_rss").all():
        issues.append("Gap6: per-flow memory is not sampled process RSS")

    return issues


def validate_leakage_audits(reports_dir: Path) -> list[str]:
    """Return issues from all leakage audit JSON files."""
    issues = []
    audit_files = sorted(reports_dir.glob("*_leakage_audit.json"))
    if not audit_files:
        issues.append("Gap7: no leakage audit files found")
        return issues
    for f in audit_files:
        with open(f, encoding="utf-8") as fh:
            report = json.load(fh)
        if not report.get("passed"):
            n_viol = len(report.get("violations", []))
            issues.append(f"Gap7: leakage audit FAILED in {f.name} ({n_viol} violations)")
    return issues


def validate_manifests(manifest_dir: Path) -> list[str]:
    issues = []
    for exp in SUPPORTED_EXPERIMENTS:
        for seed in FROZEN_SEEDS:
            matches = []
            if manifest_dir.exists():
                for path in manifest_dir.glob(f"{exp}_s{seed}_*.json"):
                    with open(path, encoding="utf-8") as file:
                        manifest = json.load(file)
                    if manifest.get("data_mode") == "real":
                        matches.append((path, manifest))
            if not matches:
                issues.append(f"Missing real experiment manifest: {exp} seed={seed}")
                continue
            path, manifest = max(
                matches,
                key=lambda item: item[1].get("created_at", ""),
            )
            if manifest.get("status") not in {"completed", "validated"}:
                issues.append(f"Latest run manifest is not complete: {path.name}")
            completed = [
                saved for _, saved in matches
                if saved.get("status") in {"completed", "validated"}
            ]
            if manifest.get("schema_version") == 2:
                # Legacy runs used different RF defaults. Never use their outputs
                # to satisfy requirements for the current model and cohort.
                from src.utils.experiment_manifest import verify_outputs
                completed = [
                    saved for saved in completed
                    if saved.get("schema_version") == 2
                    and all(saved.get(key) == manifest.get(key) for key in (
                        "model_hash", "feature_mapping_hash", "source_split_hash"
                    ))
                ]
                for saved in completed:
                    issues.extend(verify_outputs(saved, manifest_dir.resolve().parents[1]))
            for saved in completed:
                if not saved.get("archive_hashes"):
                    issues.append("Run manifest lacks archive metadata")
                if not saved.get("source_split_hash"):
                    issues.append("Run manifest lacks source split hash")
                if not saved.get("model_hash") or not saved.get("feature_mapping_hash"):
                    issues.append("Run manifest lacks frozen model/feature hashes")
                if not saved.get("software_versions") or not saved.get("hardware"):
                    issues.append("Run manifest lacks software/hardware provenance")
                for dataset, expected_status in (
                    ("cic", "crc_passed"),
                    ("unsw", "stream_listing_passed"),
                ):
                    archive = saved.get("archive_hashes", {}).get(dataset, {})
                    if archive.get("integrity_check") != expected_status:
                        issues.append(
                            f"Manifest has wrong archive integrity status for {dataset}: "
                            f"{exp} seed={seed}"
                        )
                    if len(str(archive.get("sha256", ""))) != 64:
                        issues.append(
                            f"Manifest lacks recorded SHA-256 for {dataset}: "
                            f"{exp} seed={seed}"
                        )
            model_hashes = {saved.get("model_hash") for saved in completed}
            feature_hashes = {saved.get("feature_mapping_hash") for saved in completed}
            if len(model_hashes) > 1 or len(feature_hashes) > 1:
                issues.append(f"Frozen model or feature mapping changed across runs: {exp} seed={seed}")
            output_hashes = {}
            for saved in completed:
                output_hashes.update(saved.get("output_hashes", {}))
            required_output_keys = {
                "attack_results", "attack_flow_results", "attack_validity",
                "attack_summary", "attack_seed_summary", "attack_plot",
                "shap_reliability", "shap_summary", "shap_pairs",
                "shap_pair_counts", "shap_missing", "shap_plot",
                "xai_latency", "xai_latency_flows", "xai_latency_summary",
                "xai_capture", "xai_latency_plot",
            }
            if manifest.get("schema_version") == 2:
                from src.evaluation.replay import explanation_hashes
                try:
                    output_hashes.update(explanation_hashes(manifest_dir.parent, manifest))
                except (KeyError, ValueError, OSError) as exc:
                    issues.append(f"Invalid explanation release: {exc}")
            missing_outputs = required_output_keys - set(output_hashes)
            if missing_outputs:
                issues.append(
                    f"Manifest lacks evidence outputs {sorted(missing_outputs)}: {path.name}"
                )
            for key, value in output_hashes.items():
                if len(str(value)) != 64:
                    issues.append(f"Manifest output hash is not full SHA-256: {key}")
    return issues


def run_all_validations(results_root: Path = Path("results")) -> dict:
    """Run all gap validations and return summary."""
    tables = results_root / "tables"
    reports = results_root / "reports"

    gap4_issues = validate_gap4(
        tables / "attack_results.csv",
        tables / "attack_flow_results.csv",
    )
    gap5_issues = validate_gap5(
        tables / "shap_reliability.csv",
        tables / "shap_pair_counts.csv",
        tables / "shap_pair_manifest.csv",
    )
    gap6_issues = validate_gap6(
        tables / "xai_latency.csv",
        tables / "xai_latency_flows.csv",
    )
    gap7_issues = validate_leakage_audits(reports)
    manifest_issues = validate_manifests(results_root / "manifests")

    all_issues = gap4_issues + gap5_issues + gap6_issues + gap7_issues + manifest_issues
    return {
        "gap4_issues": gap4_issues,
        "gap5_issues": gap5_issues,
        "gap6_issues": gap6_issues,
        "gap7_issues": gap7_issues,
        "manifest_issues": manifest_issues,
        "total_issues": len(all_issues),
        "passed": len(all_issues) == 0,
    }
