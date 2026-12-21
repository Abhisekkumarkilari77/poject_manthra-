"""Evaluate registered risk/selection criteria and the paired mixed SHAP extension."""
import os
import argparse
from pathlib import Path
import json
import sys

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from src.hybrid.data import digest
from src.proposed.risk import freeze, predict, evaluate
from src.evaluation.remaining_gap_gate import (
    load_remaining_gap_config,
    evaluate_gap2,
    evaluate_gap3,
    SUPPORTED_RUNS,
)
from src.explainability.conditional_separation import separation_estimate

OUT = ROOT / "results/proposed_gaps"


def analyse(tag, config, out=OUT, *, agreement=False):
    root = OUT / "replay"
    info = json.loads((root / (tag + ".json")).read_text())
    path = root / (tag + ".npz")
    frozen = ROOT / f"results/v4/reassessment/cache/{tag}.npz"
    identity = info["identity"]
    if (
        tag != f"{identity['experiment']}_s{identity['seed']}"
        or not identity["leakage_passed"]
    ):
        raise ValueError("Invalid provenance")
    if (
        info["signature"]
        != [
            digest(ROOT / "scripts/prepare_proposed_replay.py"),
            digest(frozen),
            identity["model_hash"],
            identity["leakage_audit_sha256"],
        ]
        or digest(path) != info["digest"]
    ):
        raise ValueError(f"Stale cache for {tag}")
    with np.load(frozen) as f, np.load(path) as details:

        def inputs(name):
            return np.column_stack(
                [f[name + "_U"], f[name + "_D"], details[name + "_v"]]
            )

        fusion, policies = freeze(
            inputs("selection"),
            f["selection_label"],
            f["selection_y"],
            f["selection_group"],
            config["gap3"],
            agreement=agreement,
        )
        pred = f["target_label"]
        scores, choices = predict(fusion, policies, inputs("target"), pred)
        y = f["target_y"]
        risks, selective, oracle = evaluate(scores, choices, pred, y, identity)
        ids = details["ids"]
        if not np.array_equal(details["labels"], y[ids]) or not np.array_equal(
            details["prediction"], pred[ids]
        ):
            raise ValueError(f"SHAP and frozen cohort mismatch for {tag}")
        p = details["probability"]
        ref = details["masked"][1:].mean(axis=0)
        signed = (2 * pred[ids].astype(float) - 1) * (p - ref)
        sep = separation_estimate(signed, pred[ids] == y[ids])
        if not np.isclose(
            sep["separation"], info["shap"]["balanced_separation"], equal_nan=True
        ):
            raise ValueError("Deletion replay failed")
        # A paired sensitivity check. Choose the opposite reference class
        # from the frozen prediction, never the target label.
        backgrounds = details["masked"][1:]
        opposite = np.where(
            pred[ids] == 1, backgrounds[:8].mean(0), backgrounds[8:].mean(0)
        )
        contrast = separation_estimate(
            (2 * pred[ids].astype(float) - 1) * (p - opposite), pred[ids] == y[ids]
        )
        shap = dict(
            **identity,
            **info["shap"],
            status=sep["status"],
            contrast_separation=contrast["separation"],
        )
        policy = dict(
            fusion="agreement" if agreement else "rank",
            weights=None if agreement else fusion.weights.tolist(),
            policies=policies,
        )
        arrays = dict(
            risk=scores["A7_U_D_V"],
            **{f"{m['method']}_{m['target_coverage']}": mask for m, mask in choices},
        )
        np.savez_compressed(out / "decisions" / (tag + ".npz"), **arrays)
    return risks, selective, oracle, shap, policy


def verify_gaps(risk, policy, config):
    g2 = evaluate_gap2(risk, config["gap2"])
    g3 = evaluate_gap3(policy, config["gap3"])
    # The historical checker verifies FPR and recall but omits actual coverage.
    selected = policy[policy.method == "qacs_three_signal"]
    g3["actual_coverage_pass"] = bool(
        selected.coverage.ge(selected.target_coverage).all()
    )
    if not g3["actual_coverage_pass"] and g3["status"] == "filled":
        g3["status"] = "not_filled"
    if "coverage_gates_passed" in g3:
        for i, cov in enumerate(config["gap3"]["coverages"]):
            part = selected[selected.target_coverage == cov]
            if not part.coverage.ge(cov).all():
                g3["coverage_gates_passed"][i] = False
    return g2, g3


def main(agreement=False):
    out = OUT / "agreement" if agreement else OUT
    config = load_remaining_gap_config(ROOT / "configs/remaining_gaps.yaml")
    (out / "decisions").mkdir(exist_ok=True, parents=True)
    r, s, o, h, policies = [], [], [], [], {}
    for exp, seed in sorted(SUPPORTED_RUNS):
        tag = f"{exp}_s{seed}"
        print("Verifying", tag, flush=True)
        risk, selective, oracle, shap, policy = analyse(
            tag, config, out, agreement=agreement
        )
        r.extend(risk)
        s.extend(selective)
        o.extend(oracle)
        h.append(shap)
        policies[tag] = policy
    risk, policy, oracle, shap = map(pd.DataFrame, (r, s, o, h))
    g2, g3 = verify_gaps(risk, policy, config)
    idx = ["experiment", "seed"]
    old = ROOT / "results/hybrid_gaps"
    historical = pd.read_csv(ROOT / "results/joint_gap23_v1/RISK_ABLATION_RESULTS.csv")
    reference = (
        historical[historical.config.eq("J01_D_only")].set_index(idx).sort_index()
    )
    comparison = risk[risk.method.eq("A2_D_only")].set_index(idx).sort_index()
    if not (
        comparison.index.equals(reference.index)
        and reference.model_hash.equals(comparison.model_hash)
        and np.allclose(comparison.aurc, reference.aurc, atol=1e-10, rtol=0)
    ):
        raise ValueError("Frozen classifier or D-only reference changed")
    wide = risk.pivot(index=idx, columns="method", values="aurc")
    wide["best_single"] = wide[["A1_U_only", "A2_D_only", "A3_V_only"]].min(axis=1)
    wide["relative_improvement"] = 1 - wide.A7_U_D_V / wide.best_single
    if not np.allclose(
        wide.best_single, reference.best_single_aurc, atol=1e-10, rtol=0
    ):
        raise ValueError("Single-signal controls changed")
    wide.to_csv(out / "paired_aurc.csv")
    base = pd.read_csv(old / "gap5_calibrated/calibrated_separation.csv")
    rand = pd.read_csv(old / "gap5/randomization.csv")
    add = pd.read_csv(old / "gap5/additivity.csv")
    shap = (
        shap.merge(base, on=idx, validate="one_to_one")
        .merge(rand, on=idx, validate="one_to_one")
        .merge(
            add[idx + ["additivity_rmse"]],
            on=idx,
            suffixes=("", "_historical"),
            validate="one_to_one",
        )
    )
    if (
        len(shap) != 18
        or not np.allclose(
            shap.mean_separation, shap.cal_signed_sep, equal_nan=True, atol=1e-10
        )
        or not np.allclose(
            shap.additivity_rmse, shap.additivity_rmse_historical, atol=1e-12
        )
    ):
        raise ValueError("Different mixed cohort or explainer")
    shap["separation_pass"] = shap.balanced_separation.ge(0.05)
    shap["extension_pass"] = (
        shap.separation_pass
        & shap.unique_rows.ge(500)
        & shap.additivity_rmse.le(0.001)
        & shap.model_randomisation_cosine.le(0.50)
    )
    g5 = dict(
        mixed_mean_pass=int(shap.mean_separation.ge(0.05).sum()),
        mixed_balanced_pass=int(shap.separation_pass.sum()),
        contrast_diagnostic_pass=int(shap.contrast_separation.ge(0.05).sum()),
        mixed_joint_pass=int(shap.extension_pass.sum()),
        status="extension_only",
        randomization="historical mixed cohort, unchanged classifier and TreeSHAP",
    )
    for name, table in (
        ("gap2", risk),
        ("gap3", policy),
        ("gap3_bounds", oracle),
        ("gap5", shap),
    ):
        table.to_csv(out / (name + ".csv"), index=False)
    (out / "frozen_policies.json").write_text(json.dumps(policies, indent=2))
    summary = dict(gap2=g2, gap3=g3, gap5=g5)
    print(json.dumps(summary, indent=2))
    (out / "gates.json").write_text(json.dumps(summary, indent=2))
    print(
        policy[policy.method == "qacs_three_signal"]
        .groupby("target_coverage")[
            ["cap_pass", "joint_pass", "coverage", "auto_recall_loss", "fpr_accepted"]
        ]
        .mean()
        .to_string()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--agreement",
        action="store_true",
        help="Use fixed signal agreement and conservative threshold ties",
    )
    main(parser.parse_args().agreement)
