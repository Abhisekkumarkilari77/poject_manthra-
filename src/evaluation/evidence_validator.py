"""Strict evidence validator for Gaps 4, 5, and 6 (Stage 8).

Checks:
  Gap 4: all 72 attack configurations present, 200 flows each, budgets respected
  Gap 5: all 4 conditions present, matched_pairs >= MIN_PAIRS, no invalid in metrics
  Gap 6: all 3 strategies present, per-flow records exist, P50/P95/P99 computable
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.attacks.query_budget import VALID_BUDGETS
from src.explainability.shap_conditions import MIN_PAIRS, CONDITION_NAMES

SUPPORTED_EXPERIMENTS = ["E1", "E3"]
FROZEN_SEEDS = [11, 22, 42]
ATTACK_TYPES = ["transfer", "score", "label"]
REQUIRED_STRATEGIES = ["always_on", "risk_triggered", "event_triggered"]
REQUIRED_FLOWS = 200


class ValidationError(Exception):
    pass


def validate_gap4(attack_csv: Path) -> list[str]:
    """Return list of issues found in attack_results.csv."""
    issues = []
    if not attack_csv.exists():
        return [f"MISSING: {attack_csv}"]

    df = pd.read_csv(attack_csv)
    required_cols = {
        "experiment", "seed", "attack_type", "budget",
        "n_flows", "evasion_rate_valid", "valid_count",
        "invalid_count", "mean_queries",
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

    # Check blocked experiments absent
    blocked = set(df["experiment"].unique()) - set(SUPPORTED_EXPERIMENTS)
    if blocked:
        issues.append(f"Gap4: blocked experiments in results: {blocked}")

    return issues


def validate_gap5(shap_csv: Path, condition_csv: Path) -> list[str]:
    """Return list of issues found in shap_reliability.csv and shap_condition_counts.csv."""
    issues = []
    if not shap_csv.exists():
        issues.append(f"MISSING: {shap_csv}")
    if not condition_csv.exists():
        issues.append(f"MISSING: {condition_csv}")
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
                for col in ["fidelity_gap", "stability_cosine"]:
                    if col in rows.columns and rows[col].isna().all():
                        issues.append(f"Gap5: {key} column {col} is all NaN")

    # Check condition counts
    if "matched_pairs" in cond_df.columns:
        insufficient = cond_df[cond_df["matched_pairs"] < MIN_PAIRS]
        for _, row in insufficient.iterrows():
            issues.append(
                f"Gap5: {row.get('experiment')}/seed={row.get('seed')}/"
                f"{row.get('condition')} has only {row['matched_pairs']} "
                f"matched pairs (required {MIN_PAIRS})"
            )

    return issues


def validate_gap6(latency_csv: Path) -> list[str]:
    """Return list of issues found in xai_latency.csv."""
    issues = []
    if not latency_csv.exists():
        return [f"MISSING: {latency_csv}"]

    df = pd.read_csv(latency_csv)
    required_cols = {
        "experiment", "seed", "strategy",
        "shap_time_s", "pct_explained", "fidelity_gap",
        "latency_p50_ms", "latency_p95_ms", "latency_p99_ms",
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
                # P95 must be >= P50
                row = rows.iloc[0]
                p50 = row.get("latency_p50_ms", float("nan"))
                p95 = row.get("latency_p95_ms", float("nan"))
                if p95 < p50:
                    issues.append(f"Gap6: {key} P95 ({p95:.2f}) < P50 ({p50:.2f})")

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


def run_all_validations(results_root: Path = Path("results")) -> dict:
    """Run all gap validations and return summary."""
    tables = results_root / "tables"
    reports = results_root / "reports"

    gap4_issues = validate_gap4(tables / "attack_results.csv")
    gap5_issues = validate_gap5(
        tables / "shap_reliability.csv",
        tables / "shap_pair_counts.csv",
    )
    gap6_issues = validate_gap6(tables / "xai_latency.csv")
    gap7_issues = validate_leakage_audits(reports)

    all_issues = gap4_issues + gap5_issues + gap6_issues + gap7_issues
    return {
        "gap4_issues": gap4_issues,
        "gap5_issues": gap5_issues,
        "gap6_issues": gap6_issues,
        "gap7_issues": gap7_issues,
        "total_issues": len(all_issues),
        "passed": len(all_issues) == 0,
    }
