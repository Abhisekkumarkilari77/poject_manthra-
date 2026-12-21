"""Independently verify the Gap 1 CSV experiment and summarize unresolved gaps."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.hybrid.data import digest, PAIRS, checked, load
from src.evaluation.remaining_gap_gate import SUPPORTED_RUNS
from scripts.run_proposed_gap1 import metrics, CAPS
from scripts.evaluate_proposed_gaps import OUT


def verify_csv():
    folder = OUT / "gap1_csv"
    grid = pd.read_csv(folder / "target_metrics.csv", float_precision="round_trip")
    expected = {(exp, seed, cap) for exp, seed in SUPPORTED_RUNS for cap in CAPS}
    if (
        len(grid) != 36
        or set(zip(grid.experiment, grid.seed, grid.source_fpr_cap)) != expected
    ):
        raise ValueError("Incomplete Gap 1 experiment")
    candidates = pd.read_csv(
        folder / "source_selection.csv", float_precision="round_trip"
    )
    labels = {}
    model_hashes = {}
    for role in ("cic", "unsw_tgt", "unsw_src", "ton"):
        d = load(role)
        labels[role] = np.load(checked(role, "labels"))[d.rows]
        if role == "unsw_tgt":
            continue
        groups = pd.util.hash_pandas_object(
            pd.DataFrame(d.raw[:, :3]), index=False
        ).to_numpy()
        for seed in (11, 22, 42):
            tag = f"{role}_{seed}"
            model_hashes[role, seed] = digest(folder / (tag + ".joblib"))
            with np.load(folder / (tag + ".npz")) as arr:
                parts = [arr[k] for k in ("train", "cal", "val", "fval")]
            if not np.array_equal(
                np.sort(np.concatenate(parts)), np.arange(len(groups))
            ):
                raise ValueError("Partition mismatch")
            if sum(len(np.unique(groups[k])) for k in parts) != len(np.unique(groups)):
                raise ValueError("Duplicate overlap")
    for r in grid.itertuples():
        src, tgt = PAIRS[r.experiment]
        if r.model_hash != model_hashes[src, r.seed] or r.source_fpr > r.source_fpr_cap:
            raise ValueError("Incorrect model hash or threshold")
        subset = candidates[
            (candidates.source == src)
            & (candidates.seed == r.seed)
            & (candidates.source_fpr_cap == r.source_fpr_cap)
        ]
        best = subset.sort_values(
            ["source_recall", "source_fpr", "validation_auc"],
            ascending=[False, True, False],
        ).iloc[0]
        if len(subset) != 4 or r.model != best.model or r.threshold != best.threshold:
            raise ValueError("Source selection replay failed")
        with np.load(folder / f"{r.experiment}_{r.seed}.npz") as data:
            check = metrics(labels[tgt], data[r.model], r.threshold)
        if not all(np.isclose(getattr(r, k), v) for k, v in check.items()):
            raise ValueError("Target metric replay failed")
    return grid


def main():
    grid = verify_csv()
    old = pd.read_csv(
        ROOT
        / "results/replacement_classifier/step2-step3-full-20261220/metrics/target_metrics.csv"
    )
    keys = ["experiment", "seed", "source_fpr_cap"]
    scores = ["balanced_accuracy", "attack_recall", "fpr"]
    comp = grid.merge(
        old[keys + scores], on=keys, suffixes=("", "_old"), validate="one_to_one"
    )
    if len(comp) != 36:
        raise ValueError("Unmatched historical experiment")
    for k in scores:
        comp[k + "_change_pp"] = 100 * (comp[k] - comp[k + "_old"])
    comp.to_csv(OUT / "gap1_comparison.csv", index=False)
    g = json.loads((OUT / "gates.json").read_text())
    policy = pd.read_csv(OUT / "gap3.csv")
    selected = policy[policy.method == "qacs_three_signal"]
    limits = pd.read_csv(OUT / "gap3_bounds.csv")
    shap = pd.read_csv(OUT / "gap5.csv")
    lines = [
        "# Proposed system evaluation",
        "",
        "## Gap 1 · Cross-benchmark transfer",
        "",
        "The uniform PCAP experiment is blocked. The separate CSV comparison uses packet counts, duration and protocol. "
        "The historical and new runs share direction, seed and cap identifiers but differ in cohort construction. Changes are descriptive.",
        "",
        f"**{grid.gate_pass.sum()}/36 checks passed** with {grid.collapse.sum()} prediction collapses.",
        "",
        "| Direction | Source cap | Balanced accuracy | Attack recall | FPR | Change in balanced accuracy (pp) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for (exp, cap), part in comp.groupby(["experiment", "source_fpr_cap"]):
        lines.append(
            f"| {exp} | {cap:.0%} | {part.balanced_accuracy.mean():.2%} | {part.attack_recall.mean():.2%} | {part.fpr.mean():.2%} | {part.balanced_accuracy_change_pp.mean():+.2f} |"
        )
    lines.extend(
        [
            "",
            f"All checks averaged {grid.balanced_accuracy.mean():.2%} balanced accuracy, {grid.attack_recall.mean():.2%} attack recall and {grid.fpr.mean():.2%} FPR.",
            "",
            "## Gaps 2 and 3 · Frozen historical classifiers",
            "",
            "These scores use the 18 frozen F6 runs. They do not validate the new Gap 1 models.",
            "",
        ]
    )
    gate = g["gap2"]
    if "fusion_aurc" in gate:
        lines.append(
            f"Fusion AURC was {gate['fusion_aurc']:.4f} against {gate['control_aurc']:.4f} for the best single control. "
            f"Mean paired improvement was {gate['improvement_fraction']:.2%} with a 95% lower bound of {gate['paired_improvement_ci95_lower']:.2%}."
        )
    lines += [
        "",
        f"Gap 2 status is **{gate['status']}**. Gap 3 status is **{g['gap3']['status']}**.",
        "",
        "| Coverage target | Mean coverage | Mean FPR | FPR within cap | No automatic recall loss | All per-run constraints | Impossible even with perfect inspection |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for cov, f in selected.groupby("target_coverage"):
        blocked = (~limits[limits.coverage == cov].feasible).sum()
        lines.append(
            f"| {cov:.0%} | {f.coverage.mean():.2%} | {f.fpr_accepted.mean():.2%} | {f.cap_pass.sum()}/18 | {(f.auto_recall_loss==0).sum()}/18 | {f.joint_pass.sum()}/18 | {blocked}/18 |"
        )
    lines.extend(
        [
            "",
            "The uncertainty comparator uses U alone. Prior comparisons that used distance as the uncertainty baseline are not equivalent.",
            "",
            "## Gap 5 · Mixed-cohort SHAP deletion",
            "",
            f"The original signed mean-background score cleared 0.05 in {shap.mean_separation.ge(.05).sum()}/18 runs. "
            f"The balanced source background cleared it in {shap.separation_pass.sum()}/18. "
            f"The opposite-class sensitivity check cleared it in {shap.contrast_separation.ge(.05).sum()}/18.",
            "",
            f"Each mixed cohort has {shap.unique_rows.min()} distinct rows. Maximum raw probability additivity RMSE was {shap.additivity_rmse.max():.3g}. "
            f"Historical mixed-cohort randomization cosine reached {shap.model_randomisation_cosine.max():.4f}.",
            "",
            "This extension does not replace the original adversarial-pair evaluation. The earlier checks and all passed gaps remain separate.",
        ]
    )
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    files = [p for p in OUT.rglob("*") if p.is_file() and p.name != "hashes.json"]
    files += list((ROOT / "src/proposed").glob("*.py")) + list(
        (ROOT / "scripts").glob("*proposed*.py")
    )
    (OUT / "hashes.json").write_text(
        json.dumps({p.relative_to(ROOT).as_posix(): digest(p) for p in files}, indent=2)
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
