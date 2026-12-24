"""Master orchestrator for JCRS (Joint Class-Conditional Risk Learning & Safety-Constrained Selective Prediction)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.defense.joint_risk.joint_risk_pipeline import run_jcrs_for_bundle
from src.evaluation.remaining_gap_gate import evaluate_gap2, evaluate_gap3, load_remaining_gap_config
from src.evaluation.remaining_replay import iter_all_18_bundles, provenance
from src.evaluation.statistical_validation import apply_holm_to_results, paired_comparison


def main() -> None:
    parser = argparse.ArgumentParser(description="JCRS Unified Gap 2 & Gap 3 Pipeline")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 42])
    parser.add_argument("--coverage", type=float, nargs="+", default=[0.80, 0.95])
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--verify-registered-gates", action="store_true")
    parser.add_argument("--run-tests", action="store_true")
    args = parser.parse_args()
    if not args.all:
        parser.print_help()
        return

    t0 = time.perf_counter()
    cfg = yaml.safe_load((ROOT / "configs" / "joint_gap23.yaml").read_text(encoding="utf-8"))
    out_dir = ROOT / cfg["experiment"]["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    fpr_limits = cfg["gap3"]["accepted_fpr_limits"]

    all_gap2 = []
    all_gap3 = []
    all_feas = []
    all_frozen = []
    all_oof = []
    prov_rows = []
    run_meta = []

    for exp, src, tgt, seed, bundle, test in iter_all_18_bundles():
        if seed not in args.seeds:
            continue
        prov_rows.append(provenance(exp, seed, bundle))
        res = run_jcrs_for_bundle(
            exp=exp,
            seed=seed,
            bundle=bundle,
            test=test,
            coverages=list(args.coverage),
            fpr_limits=list(fpr_limits),
            cfg=cfg,
        )
        all_gap2.extend(res["gap2_rows"])
        all_gap3.extend(res["gap3_rows"])
        all_feas.extend(res["feasibility_rows"])
        all_frozen.extend(res["frozen_policies"])
        all_oof.extend(res["oof_rows"])
        run_meta.append(
            {
                "experiment": exp,
                "seed": int(seed),
                "best_single_source": res["best_single_name"],
                "gate_fallback": res["gate_fallback"],
            }
        )
        g2_j17 = next(r for r in res["gap2_rows"] if r["config"] == "J17_JCRS_Full")
        g2_d = next(r for r in res["gap2_rows"] if r["config"] == "J01_D_only")
        print(
            f"[JCRS] {exp} s{seed}: D={g2_d['aurc']:.4f}, J17={g2_j17['aurc']:.4f}, "
            f"fallback={res['gate_fallback']}",
            flush=True,
        )

    prov_df = pd.DataFrame(prov_rows)
    df2 = pd.DataFrame(all_gap2).merge(prov_df, on=["experiment", "seed"], how="left")
    df3 = pd.DataFrame(all_gap3).merge(prov_df, on=["experiment", "seed"], how="left")

    df2.to_csv(out_dir / "RISK_ABLATION_RESULTS.csv", index=False)
    df3.to_csv(out_dir / "COVERAGE_FPR_RESULTS.csv", index=False)
    pd.DataFrame(all_oof).to_csv(out_dir / "OOF_SCORES.csv", index=False)
    (out_dir / "FROZEN_POLICIES.json").write_text(json.dumps(all_frozen, indent=2), encoding="utf-8")
    (out_dir / "INFEASIBILITY_CERTIFICATES.json").write_text(json.dumps(all_feas, indent=2), encoding="utf-8")

    # Best single signal comparison & direction-level summary
    j00 = df2[df2["config"] == "J00_Best_Single"][["experiment", "seed", "aurc"]].rename(columns={"aurc": "j00_aurc"})
    stat_rows = []
    for cid in ["J04_Multiview_Vstar", "J05_Cond_Heads", "J06_Pairwise_Rank", "J07_GroupDRO", "J12_JCRS_3Sig", "J17_JCRS_Full"]:
        sub = df2[df2["config"] == cid].merge(j00, on=["experiment", "seed"])
        stat_rows.append(paired_comparison(sub["j00_aurc"], sub["aurc"], f"J00_minus_{cid}"))
    apply_holm_to_results(stat_rows).to_csv(out_dir / "BEST_SINGLE_SIGNAL_COMPARISON.csv", index=False)

    dir_imp = (
        df2[df2["config"].isin(["J01_D_only", "J02_R8_Guarded", "J03_R10_D_PCA", "J12_JCRS_3Sig", "J17_JCRS_Full"])]
        .groupby(["experiment", "config"])[["aurc", "rel_gain_vs_d_pct", "rel_gain_vs_best_single_pct", "error_auroc"]]
        .mean()
        .reset_index()
    )
    dir_imp.to_csv(out_dir / "DIRECTION_LEVEL_IMPROVEMENT.csv", index=False)

    # Registered Gap 2 & Gap 3 Gates
    reg_cfg = load_remaining_gap_config()
    g2_gate_cfg = {**reg_cfg["gap2"], "required_methods": ["A1_U_only", "A2_D_only", "A3_V_only", "A7_U_D_V"]}
    g2_eval = {}
    for cid in ["J12_JCRS_3Sig", "J17_JCRS_Full"]:
        cmap = {"U_only": "A1_U_only", "J01_D_only": "A2_D_only", "V_pca_only": "A3_V_only", cid: "A7_U_D_V"}
        sub = df2[df2["config"].isin(cmap)].copy()
        sub["method"] = sub["config"].map(cmap)
        sub["collapse"] = sub["collapsed"].astype(bool)
        g2_eval[cid] = evaluate_gap2(sub, g2_gate_cfg)
    (out_dir / "GAP2_REGISTERED_GATE.json").write_text(json.dumps(g2_eval, indent=2), encoding="utf-8")

    auto_df = df3[(df3["policy"] == "P1_automatic") & (df3["target_coverage"] == float(args.coverage[0]))].copy()
    auto_df["method"] = "rf_no_abstention"
    auto_df["target_coverage"] = 1.0
    g3_eval = {}
    for pname in ["J14_Exact_Pareto", "J15_Conformal_Pareto", "J16_Specialist_Verifier"]:
        comp = df3[df3["policy"] == "P_D_Pareto"].copy()
        comp["method"] = "uncertainty_only"
        fus = df3[df3["policy"] == pname].copy()
        fus["method"] = "qacs_three_signal"
        g3_eval[pname] = evaluate_gap3(pd.concat([auto_df, comp, fus], ignore_index=True), reg_cfg["gap3"])
    (out_dir / "GAP3_REGISTERED_GATE.json").write_text(json.dumps(g3_eval, indent=2), encoding="utf-8")

    comp_matrix = pd.DataFrame(
        [
            {
                "gap": "Gap 2 (J12_JCRS_3Sig)",
                "status": g2_eval["J12_JCRS_3Sig"]["status"],
                "primary_metric": f"AURC={g2_eval['J12_JCRS_3Sig'].get('fusion_aurc', float('nan')):.4f}",
                "ci95_lower": f"{g2_eval['J12_JCRS_3Sig'].get('paired_improvement_ci95_lower', float('nan')):.4f}",
            },
            {
                "gap": "Gap 2 (J17_JCRS_Full)",
                "status": g2_eval["J17_JCRS_Full"]["status"],
                "primary_metric": f"AURC={g2_eval['J17_JCRS_Full'].get('fusion_aurc', float('nan')):.4f}",
                "ci95_lower": f"{g2_eval['J17_JCRS_Full'].get('paired_improvement_ci95_lower', float('nan')):.4f}",
            },
            {
                "gap": "Gap 3 (J15_Conformal_Pareto)",
                "status": g3_eval["J15_Conformal_Pareto"]["status"],
                "primary_metric": str(g3_eval["J15_Conformal_Pareto"].get("coverage_gates_passed")),
                "ci95_lower": str(g3_eval["J15_Conformal_Pareto"].get("accepted_recall_gain_ci95_lower")),
            },
            {
                "gap": "Gap 3 (J16_Specialist_Verifier)",
                "status": g3_eval["J16_Specialist_Verifier"]["status"],
                "primary_metric": str(g3_eval["J16_Specialist_Verifier"].get("coverage_gates_passed")),
                "ci95_lower": str(g3_eval["J16_Specialist_Verifier"].get("accepted_recall_gain_ci95_lower")),
            },
        ]
    )
    comp_matrix.to_csv(out_dir / "JOINT_GAP23_COMPLETION_MATRIX.csv", index=False)

    test_res = {"ran": False}
    if args.run_tests:
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "pytest", "tests/test_joint_gap23.py", "-q"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        test_res = {"ran": True, "returncode": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}
    (out_dir / "TEST_REPORT.json").write_text(json.dumps(test_res, indent=2), encoding="utf-8")

    elapsed = round(time.perf_counter() - t0, 2)
    (out_dir / "EXPERIMENT_MANIFEST.json").write_text(
        json.dumps({"runs": len(run_meta), "elapsed_s": elapsed, "run_meta": run_meta}, indent=2),
        encoding="utf-8",
    )

    summary2 = df2.groupby("config")[["aurc", "rel_gain_vs_d_pct", "rel_gain_vs_best_single_pct", "error_auroc", "collapsed"]].mean().round(4)
    summary3 = df3.groupby(["target_coverage", "policy"])[["coverage", "accepted_fpr", "auto_recall", "auto_recall_loss", "passes_fpr_cap", "passes_zero_recall_loss"]].mean().round(4)
    report_md = "\n".join(
        [
            "# JCRS-V1 Joint Gap 2 & Gap 3 Scientific Report",
            f"- Runs: {len(run_meta)} (`E1-E6 x seeds {args.seeds}`), elapsed `{elapsed}s`",
            "\n## Gap 2 Summary\n```text\n" + summary2.to_string() + "\n```",
            "\n## Gap 3 Summary\n```text\n" + summary3.to_string() + "\n```",
            "\n## Registered Gate 2\n```json\n" + json.dumps(g2_eval, indent=2) + "\n```",
            "\n## Registered Gate 3\n```json\n" + json.dumps(g3_eval, indent=2) + "\n```",
        ]
    )
    (out_dir / "JOINT_GAP23_SCIENTIFIC_REPORT.md").write_text(report_md, encoding="utf-8")

    print(f"JCRS completed in {elapsed}s")
    print(summary2.to_string())
    print("\n=== Gap 3 Summary ===")
    print(summary3.to_string())
    print("\n=== Registered Gates ===")
    print(json.dumps({"gap2": g2_eval, "gap3": g3_eval}, indent=2))


if __name__ == "__main__":
    main()
