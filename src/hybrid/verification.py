"""Replay evidence against the pinned inputs and registered criteria."""
import json
from functools import lru_cache
import numpy as np
import pandas as pd
import joblib
from src.evaluation.remaining_gap_gate import SUPPORTED_RUNS
from .data import PAIRS, load, labels, split
from .contrasts import ablations
from .adaptation import subset


def replay(out, manifest, gates):
    cohort = lru_cache(None)(load)

    @lru_cache(None)
    def holdout(target, seed):
        d = cohort(target)
        _, idx = split(d.groups, seed, False)
        limit = manifest["row_limit_per_partition"]
        if limit:
            idx = idx[subset(len(idx), limit, seed + 1)]
        return d.rows[idx], labels(target, d, idx), d.raw[idx]

    seen = set()
    for b in manifest["bundles"]:
        tag = b["bundle"]
        model = joblib.load(out / (tag + ".joblib"))
        rows = gates[gates.bundle == tag]
        with np.load(out / (tag + ".npz")) as arrays:
            yv = labels(b["source"], cohort(b["source"]), arrays["val"])
            val = arrays["validation"]
        for exp, group in rows.groupby("experiment"):
            source, target = PAIRS[exp]
            if exp not in b["experiments"] or source != b["source"]:
                raise ValueError("Mismatched bundle direction")
            ids, y, x = holdout(target, b["seed"])
            z = model.predict(x)[0]
            for r in group.itertuples():
                if (
                    r.seed != b["seed"]
                    or r.source != source
                    or r.target != target
                    or (r.protocol == "S") != (model.adaptation is None)
                ):
                    raise ValueError("Inconsistent run provenance")
                choice = model.choices[r.protocol, r.cap]
                if choice["fusion"] != r.fusion or choice["feasible"] != r.feasible:
                    raise ValueError("Incorrect fusion or feasibility")
                if r.feasible:
                    h = model.score(val, r.fusion) >= r.threshold
                    if (
                        choice["threshold"] != r.threshold
                        or h[yv == 0].mean() > r.cap
                        or h[yv == 1].mean() < 0.65
                    ):
                        raise ValueError("Frozen source operating point failed")
                with np.load(out / "predictions" / r.prediction_file) as a:
                    if not (
                        np.array_equal(ids, a["rows"])
                        and np.array_equal(y, a["labels"])
                        and np.allclose(
                            model.score(z, r.fusion),
                            a["probability"],
                            atol=1e-12,
                            rtol=1e-12,
                        )
                    ):
                        raise ValueError("Target replay failed")
                seen.add(r.Index)
    if seen != set(gates.index):
        raise ValueError("Unmatched results")


def assess(reports, gates, manifest):
    summary = []
    for (name, cap), group in gates.groupby(["protocol", "cap"]):
        complete = set(zip(group.experiment, group.seed)) == SUPPORTED_RUNS

        def add(gap, ok, reason):
            summary.append(
                dict(protocol=name, cap=cap, gap=gap, passed=bool(ok), detail=reason)
            )

        add(
            1,
            complete and group.gate_pass.all(),
            f"{group.gate_pass.sum()} of {len(group)} operating points passed",
        )
        for gap, file in enumerate(
            (
                "RISK_FUSION",
                "SELECTIVE_PREDICTION",
                "ROBUSTNESS",
                "SHAP_RELIABILITY",
                "XAI_EFFICIENCY",
            ),
            2,
        ):
            path = reports / f"GAP{gap}_{file}.csv"
            records = set()
            if path.exists():
                frame = pd.read_csv(path)
                frame = frame[(frame.protocol == name) & (frame.cap == cap)]
                records = set(zip(frame.experiment, frame.seed))
            reason = f"{len(records)} of 18 transfer runs have diagnostics"
            if records != SUPPORTED_RUNS:
                add(gap, False, reason)
            else:
                add(gap, False, reason + " with incomplete independent validation")
        leakage = json.loads((reports / "GAP7_LEAKAGE_AUDIT.json").read_text())
        add(
            7,
            leakage["independent_leakage_certification"]
            and leakage["session_disjointness_verified"]
            and not leakage["target_label_adaptation"],
            "Session identifiers unavailable for all cohorts",
        )
        contract = json.loads((reports / "GAP8_FEATURE_CONTRACT.json").read_text())
        add(8, contract["verified"], contract["reason"])
    frame = pd.DataFrame(summary)
    frame.to_csv(reports / "SCIENTIFIC_GATES.csv", index=False)
    return bool(
        frame.passed.all()
        and not manifest["exploratory"]
        and not manifest["row_limit_per_partition"]
    )


def downstream_checks(reports):
    """Per-run numerical diagnostics. These cannot certify missing cohorts."""
    ablations(reports)
    keys = ["experiment", "seed", "protocol", "cap"]
    path = reports / "GAP2_RISK_FUSION.csv"
    if path.exists():
        f = pd.read_csv(path)
        wide = f.pivot(index=keys, columns="method", values="aurc")
        control = wide[["A1_U_only", "A2_D_only", "A3_V_only"]].min(axis=1)
        wide["improvement"] = 1 - wide["A7_U_D_V"] / control.replace(0, np.nan)
        wide["improvement_vs_distance"] = 1 - wide["A7_U_D_V"] / wide[
            "A2_D_only"
        ].replace(0, np.nan)
        wide["meets_10_percent"] = wide.improvement.ge(0.1)
        wide.to_csv(reports / "RISK_IMPROVEMENT.csv")
    path = reports / "GAP3_SELECTIVE_PREDICTION.csv"
    if path.exists():
        f = pd.read_csv(path)
        if "coverage" in f:
            f["constraints_met"] = (
                f.source_feasible
                & f.coverage.ge(f.target_coverage)
                & f.accepted_fpr.le(f.cap_selective)
                & f.recall_loss.le(0)
            )
            f.to_csv(reports / "SELECTIVE_CONSTRAINTS.csv", index=False)
    path = reports / "GAP4_ROBUSTNESS.csv"
    if path.exists():
        f = pd.read_csv(path)
        cols = [
            "balanced_accuracy_loss_ci95_upper",
            "attack_recall_loss_ci95_upper",
            "fpr_increase_ci95_upper",
        ]
        if set(cols) <= set(f.columns):
            f["within_margin"] = f[cols].le(0.05).all(axis=1) & f.matched_pairs.ge(200)
            f.to_csv(reports / "ROBUSTNESS_MARGINS.csv", index=False)
