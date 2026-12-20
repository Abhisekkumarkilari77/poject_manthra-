"""Summarize paired component comparisons without selecting on target results."""
import pandas as pd


def ablations(reports):
    results = []

    def read(name):
        path = reports / (name + ".csv")
        return pd.read_csv(path) if path.exists() else pd.DataFrame()

    def add(key, scope, component, frame, measure, full, control):
        if frame.empty:
            return
        z = frame.copy()
        z["ablation"] = key
        z["scope"] = scope
        z["component"] = component
        z["metric"] = measure
        z["with_component"] = full
        z["without_component"] = control
        z["difference"] = z.with_component - z.without_component
        keep = [
            "ablation",
            "scope",
            "component",
            "experiment",
            "source",
            "seed",
            "protocol",
            "cap",
            "target_coverage",
            "metric",
            "with_component",
            "without_component",
            "difference",
        ]
        results.append(z[[c for c in keep if c in z]])

    keys = ["experiment", "seed", "protocol", "cap"]
    gates = read("CLASSIFIER_GATE_RESULTS")
    screen = read("FEATURE_ABLATION_RESULTS")
    if not screen.empty:
        by_feature = (
            screen[screen.model == "ET"]
            .pivot(index=["source", "seed"], columns="feature", values="loss")
            .reset_index()
        )
        add(
            "AB01",
            "source grouped Extra Trees",
            "packet ratios vs F6",
            by_feature,
            "log_loss",
            by_feature.F02,
            by_feature.F01,
        )
    branches = read("HYBRID_ABLATION_RESULTS")
    if not branches.empty:
        table = branches.pivot(
            index=keys, columns="control", values="roc_auc"
        ).reset_index()
        table = table.merge(gates[keys + ["roc_auc"]], on=keys, validate="one_to_one")
        for name, component, column in (
            ("AB02", "benign anchor", "SH01"),
            ("AB03", "supervised branch", "SH02"),
        ):
            add(
                name,
                "target selected fusion",
                component,
                table,
                "roc_auc",
                table.roc_auc,
                table[column],
            )
        if "SH09" in table:
            add(
                "AB04",
                "target gated vs equal weight",
                "adaptive gate",
                table,
                "roc_auc",
                table.SH09,
                table.SH03,
            )

    cv = read("PSEUDO_DOMAIN_CV")
    if not cv.empty:
        # One-factor changes at the predeclared midpoint, without refitting to targets.
        reference = dict(
            strength=0.5,
            gamma=0.5,
            conditional=True,
            protect=True,
            rank=1,
            preserve=True,
        )

        def select(changes):
            match = (cv[list(reference)] == pd.Series({**reference, **changes})).all(
                axis=1
            )
            return cv.loc[match, ["source", "seed", "ba"]]

        for key, feature, value in (
            ("AB05", "preserve", False),
            ("AB06", "strength", 0),
            ("AB07", "gamma", 0),
            ("AB08", "protect", False),
            ("AB09", "conditional", False),
        ):
            frame = select({}).merge(
                select({feature: value}), on=["source", "seed"], validate="one_to_one"
            )
            add(
                key,
                "source pseudo-domains",
                feature,
                frame,
                "balanced_accuracy",
                frame.ba_x,
                frame.ba_y,
            )
    em = read("PRIOR_SHIFT_ESTIMATION")
    if not em.empty:
        frame = em.merge(gates[keys + ["brier"]], on=keys, validate="one_to_one")
        add(
            "AB10",
            "target with fallback",
            "EM prior adjustment",
            frame,
            "brier",
            frame.brier_x,
            frame.brier_y,
        )
    risk = read("GAP2_RISK_FUSION")
    if not risk.empty:
        frame = risk.pivot(index=keys, columns="method", values="aurc").reset_index()
        add(
            "AB11",
            "target",
            "three-signal fusion vs distance",
            frame,
            "aurc",
            frame.A7_U_D_V,
            frame.A2_D_only,
        )
    policies = read("GAP3_SELECTIVE_PREDICTION")
    if "accepted_fpr" in policies:
        frame = policies[
            policies.source_feasible & (policies.method == "A7_U_D_V")
        ].merge(gates[keys + ["fpr", "attack_recall"]], on=keys, validate="many_to_one")
        add(
            "AB12",
            "target",
            "inspection",
            frame,
            "accepted_fpr",
            frame.accepted_fpr,
            frame.fpr,
        )
        add(
            "AB12",
            "target",
            "inspection",
            frame,
            "automatic_recall",
            frame.automatic_recall,
            frame.attack_recall,
        )
    if results:
        pd.concat(results, ignore_index=True).to_csv(
            reports / "PAIRED_ABLATIONS.csv", index=False
        )
