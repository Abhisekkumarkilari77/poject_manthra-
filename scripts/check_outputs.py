"""Strict evidence-artifact completeness checker for supported E1-E6 runs."""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.evaluation.evidence_validator import run_all_validations


SUPPORTED = {"E1", "E2", "E3", "E4", "E5", "E6"}
SEEDS = {11, 22, 42}
ATTACK_TYPES = {"transfer", "score", "label"}
BUDGETS = {25, 50, 100, 250}
SHAP_CONDITIONS = {"clean_source", "small_noise", "cross_benchmark", "valid_adversarial"}
XAI_STRATEGIES = {"always_on", "risk_triggered", "event_triggered"}


def main() -> None:
    errors = []
    from scripts.check_cohorts import verify_release
    try:
        verify_release()
    except (AssertionError, ValueError, KeyError, FileNotFoundError) as exc:
        errors.append(f"Classification cohort verification failed: {exc}")

    if Path("results/runs/explanations").exists():
        from scripts.replay_explanations import check_published, sealed_runs
        try:
            check_published(sealed_runs())
        except (AssertionError, ValueError, KeyError, FileNotFoundError) as exc:
            errors.append(f"Explanation replay verification failed: {exc}")

    required_files = [
        "results/tables/main_results.csv",
        "results/tables/cross_benchmark_seed_metrics.csv",
        "results/tables/cross_benchmark_summary.csv",
        "results/tables/ablation_results.csv",
        "results/tables/risk_evidence.csv",
        "results/tables/selective_results.csv",
        "results/tables/attack_results.csv",
        "results/tables/attack_validity.csv",
        "results/tables/attack_summary.csv",
        "results/tables/attack_seed_summary.csv",
        "results/tables/attack_flow_results.csv",
        "results/tables/robustness_quality.csv",
        "results/tables/shap_reliability.csv",
        "results/tables/shap_reliability_summary.csv",
        "results/tables/shap_pair_counts.csv",
        "results/tables/shap_pair_manifest.csv",
        "results/tables/shap_missing_conditions.csv",
        "results/tables/xai_latency.csv",
        "results/tables/xai_latency_summary.csv",
        "results/tables/xai_capture.csv",
        "results/tables/xai_latency_flows.csv",
        "results/tables/leakage_audit_summary.csv",
        "results/tables/feature_compatibility.csv",
        "results/tables/domain_shift_report.csv",
        "results/graphs/attack_vs_budget.png",
        "results/graphs/shap_reliability.png",
        "results/graphs/xai_latency.png",
        "results/graphs/cross_benchmark_heatmap.png",
        "results/graphs/cross_benchmark_macro_f1.png",
        "results/graphs/cross_benchmark_recall_fpr.png",
    ]
    missing = [path for path in required_files if not Path(path).exists()]
    if missing:
        errors.extend([f"Missing required artifact: {path}" for path in missing])

    tables = {
        "ablation": Path("results/tables/ablation_results.csv"),
        "selective": Path("results/tables/selective_results.csv"),
        "attack": Path("results/tables/attack_results.csv"),
        "shap": Path("results/tables/shap_reliability.csv"),
        "xai": Path("results/tables/xai_latency.csv"),
    }
    present_tables = {name: path.exists() for name, path in tables.items()}
    if all(present_tables.values()):
        abl = pd.read_csv(tables["ablation"])
        sel = pd.read_csv(tables["selective"])
        atk = pd.read_csv(tables["attack"])
        shap = pd.read_csv(tables["shap"])
        xai = pd.read_csv(tables["xai"])

        for name, df in (
            ("ablation", abl),
            ("selective", sel),
            ("attack", atk),
            ("shap", shap),
            ("xai", xai),
        ):
            unexpected = set(df["experiment"].astype(str).unique()) - SUPPORTED
            if unexpected:
                errors.append(f"{name} table contains unsupported experiments: {sorted(unexpected)}")

        for exp in SUPPORTED:
            for seed in SEEDS:
                if not (
                    ((abl["experiment"] == exp) & (abl["seed"] == seed)).any()
                    if "seed" in abl
                    else False
                ):
                    errors.append(f"Missing ablation evidence: {exp} seed {seed}")
                if not (
                    ((sel["experiment"] == exp) & (sel["seed"] == seed)).any()
                    if "seed" in sel
                    else False
                ):
                    errors.append(f"Missing selective evidence: {exp} seed {seed}")
                if not (
                    ((shap["experiment"] == exp) & (shap["seed"] == seed)).any()
                    if "seed" in shap
                    else False
                ):
                    errors.append(f"Missing SHAP evidence: {exp} seed {seed}")
                if not (
                    ((xai["experiment"] == exp) & (xai["seed"] == seed)).any()
                    if "seed" in xai
                    else False
                ):
                    errors.append(f"Missing XAI evidence: {exp} seed {seed}")

        if not set(abl["ablation"].unique()) >= {
            "A1_U_only", "A2_D_only", "A3_V_only",
            "A4_U_D", "A5_U_V", "A6_D_V", "A7_U_D_V",
        }:
            errors.append("Ablation table does not contain A1-A7")
        if not set(sel["method"].unique()) >= {
            "rf_no_abstention", "uncertainty_only", "qacs_three_signal"
        }:
            errors.append("Selective table does not contain all three methods")
        if not set(shap["condition"].unique()) >= SHAP_CONDITIONS:
            errors.append("SHAP table does not contain all four conditions")
        if not set(xai["strategy"].unique()) >= XAI_STRATEGIES:
            errors.append("XAI table does not contain all three strategies")

        actual_attack = set(
            zip(
                atk["experiment"].astype(str),
                atk["seed"].astype(int),
                atk["attack_type"].astype(str),
                atk["budget"].astype(int),
            )
        )
        for exp in SUPPORTED:
            for seed in SEEDS:
                for attack_type in ATTACK_TYPES:
                    for budget in BUDGETS:
                        if (exp, seed, attack_type, budget) not in actual_attack:
                            errors.append(
                                f"Missing attack evidence: {exp} seed={seed} "
                                f"{attack_type} budget={budget}"
                            )
        violations = atk[atk["mean_queries"] > atk["budget"]]
        if len(violations):
            errors.append(f"{len(violations)} attack rows exceed their query budget")

    meta_path = Path("results/runs/last_run_meta.json")
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("synthetic") is True:
            errors.append("last_run_meta.json describes a synthetic run")
    for table in (
        "results/tables/main_results.csv",
        "results/tables/ablation_results.csv",
        "results/tables/selective_results.csv",
        "results/tables/attack_results.csv",
        "results/tables/shap_reliability.csv",
        "results/tables/xai_latency.csv",
    ):
        p = Path(table)
        if p.exists():
            df = pd.read_csv(p)
            if "data_mode" in df and "synthetic" in set(df["data_mode"].astype(str)):
                errors.append(f"{table} contains synthetic evidence")

    audit_path = Path("results/tables/leakage_audit_summary.csv")
    if audit_path.exists():
        audits = pd.read_csv(audit_path)
        if "passed" in audits and not audits["passed"].fillna(False).all():
            errors.append("Leakage audit summary contains failed audits")

    validator = run_all_validations(Path("results"))
    if not validator["passed"]:
        for key in ("gap4_issues", "gap5_issues", "gap6_issues", "gap7_issues", "manifest_issues"):
            errors.extend(f"Evidence validator: {issue}" for issue in validator[key])

    if errors:
        print("Evidence completeness FAILED:")
        for error in errors:
            print(f"- {error}")
        raise SystemExit(1)
    print("All required E1-E6 evidence artifacts are complete.")


if __name__ == "__main__":
    main()
