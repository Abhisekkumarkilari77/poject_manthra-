"""Hold-out evaluation and independent evidence checks for the hybrid grid."""
from collections import defaultdict
from functools import lru_cache
import json
from time import perf_counter

import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
)
from src.evaluation.metrics import classification_metrics
from src.evaluation.statistical_tests import bootstrap_ci, paired_test, holm
from . import adaptation, downstream
from .data import SPEC, ROOT, digest, PAIRS, load, split, labels
from .models import CAPS, operating_points


def read_manifest(out):
    m = json.loads((out / "reports/EXPERIMENT_MANIFEST.json").read_text())
    if not m["complete"] or m["inputs"] != SPEC or m["audit"] or m["feasibility"]:
        raise ValueError("Expected a complete compatible training run")
    for name, h in m["code"].items():
        if digest(ROOT / name) != h:
            raise ValueError(f"Code changed since training: {name}")
    for b in m["bundles"]:
        for suffix, k in ((".joblib", "model_hash"), (".npz", "partition_hash")):
            if digest(out / (b["bundle"] + suffix)) != b[k]:
                raise ValueError(f"Invalid {k} for {b['bundle']}")
    return m


def metrics(y, p, t):
    row = dict(
        brier=brier_score_loss(y, p),
        log_loss=log_loss(y, p, labels=[0, 1]),
        ece=abs(np.bincount(np.minimum(9, (10 * p).astype(int)), weights=p - y)).sum()
        / len(y),
    )
    both = len(np.unique(y)) == 2
    if both:
        row.update(roc_auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p))
    if t is not None:
        h = p >= t
        row["collapse"] = bool(h.all() or not h.any())
        if both:
            row.update(classification_metrics(y, p, t))
            row.update(
                balanced_accuracy=(1 + row["attack_recall"] - row["fpr"]) / 2,
                mcc=matthews_corrcoef(y, h),
            )
        elif not y.any():
            row.update(fpr=h.mean())
    return row


def passed(row):
    return bool(
        row.get("balanced_accuracy", 0) >= 0.65
        and row.get("attack_recall", 0) >= 0.65
        and row.get("fpr", 1) <= 0.20
        and not row.get("collapse", True)
    )


def partition_check(d, parts):
    indices = np.concatenate(parts)
    if (
        len(np.unique(indices)) != len(indices)
        or indices.min() < 0
        or indices.max() >= len(d.raw)
    ):
        raise ValueError("Invalid or overlapping row IDs")
    unique = [np.unique(d.groups[i]) for i in parts]
    if sum(map(len, unique)) != len(np.unique(np.concatenate(unique))):
        raise ValueError("Overlapping groups")


def evaluate(out, stage="pipeline"):
    m = read_manifest(out)
    reports = out / "reports"
    tables = defaultdict(list)
    cohort = lru_cache(None)(load)
    predictions = out / "predictions"
    predictions.mkdir(exist_ok=True)
    for b in m["bundles"]:
        tag, seed = b["bundle"], b["seed"]
        print("Evaluating", tag, flush=True)
        model = joblib.load(out / (tag + ".joblib"))
        with np.load(out / (tag + ".npz")) as arrays:
            a = dict(arrays)
        s = cohort(b["source"])
        partition_check(s, [a[k] for k in ("train", "cal", "val", "fval")])
        yt = labels(b["source"], s, a["train"])
        yv = labels(b["source"], s, a["val"])
        yf = labels(b["source"], s, a["fval"])
        zf = model.predict(s.raw[a["fval"]], False)[0]
        prepared = {}
        controls = {}
        for name in ("SH01", "SH02", "SH03", "SH09"):
            if name in model.fusion:
                for point in operating_points(yv, model.score(a["validation"], name)):
                    controls[name, point["cap"]] = point["threshold"]
        for (protocol, cap), choice in model.choices.items():
            if protocol not in m["protocols"]:
                continue
            kind, t = choice["fusion"], choice["threshold"]
            val_p = model.score(a["validation"], kind)
            point = next(r for r in operating_points(yv, val_p) if r["cap"] == cap)
            if point["threshold"] != t:
                raise ValueError("Frozen threshold mismatch")
            if t is not None:
                pred = val_p >= t
                if pred[yv == 0].mean() > cap or pred[yv == 1].mean() < 0.65:
                    raise ValueError("Infeasible frozen threshold")
            tables["SOURCE_VERIFICATION"].append(
                dict(
                    bundle=tag,
                    protocol=protocol,
                    cap=cap,
                    rows=len(yf),
                    **metrics(yf, model.score(zf, kind), t),
                )
            )
            risk = None
            if t is not None:
                risk = downstream.fit_risk(
                    a["oof"],
                    a["risk_oof"],
                    yt,
                    s.groups[a["train"]],
                    kind,
                    seed,
                    t,
                    a["risk_val"],
                    model.score(a["validation"], kind) >= t,
                    yv,
                )
            prepared[protocol, cap] = risk
        for exp in b["experiments"]:
            source, target = PAIRS[exp]
            if source != b["source"] or b["target"] not in (None, target):
                raise ValueError("Direction mismatch")
            d = cohort(target)
            adapt, test = split(d.groups, seed, False)
            limit = m["row_limit_per_partition"]
            if limit:
                adapt = adapt[adaptation.subset(len(adapt), limit, seed)]
                test = test[adaptation.subset(len(test), limit, seed + 1)]
            partition_check(d, [adapt, test])
            if b["target"]:
                if not np.array_equal(a["test"], test) or not np.array_equal(
                    a["adapt"], adapt
                ):
                    raise ValueError("Adaptation split mismatch")
                za = model.predict(d.raw[adapt])[0]
            elif len(a["adapt"]) or model.adaptation is not None:
                raise ValueError("Unexpected target data in Protocol S")
            x = d.raw[test]
            start = perf_counter()
            z, risk = model.predict(x)
            seconds = perf_counter() - start
            for (protocol, cap), fit in prepared.items():
                choice = model.choices[protocol, cap]
                kind, t = choice["fusion"], choice["threshold"]
                ctx = dict(
                    experiment=exp,
                    seed=seed,
                    protocol=protocol,
                    source=source,
                    target=target,
                    cap=cap,
                    fusion=kind,
                    threshold=t,
                    bundle=tag,
                )

                def record(table, row):
                    tables[table].append(dict(**ctx, **row))

                p = model.score(z, kind)
                prior = yt.mean()
                if b["target"]:
                    est, stable = adaptation.prior_em(model.score(za, kind), prior)
                    adjusted = adaptation.adjust(p, prior, est) if stable else p
                    if (
                        t is not None
                        and len(
                            np.unique(
                                adaptation.adjust(model.score(za, kind), prior, est)
                                >= t
                            )
                        )
                        < 2
                    ):
                        adjusted, stable = p, False
                # No held-out labels enter training, policy selection or prior estimation.
                y = labels(target, d, test)
                row = metrics(y, p, t)
                key = f"{protocol}_{exp}_{seed}_{round(cap*100)}"
                save = dict(rows=d.rows[test], probability=p, labels=y)
                if protocol != "U":
                    for (name, control_cap), cutoff in controls.items():
                        if cap == control_cap:
                            control = model.score(z, name)
                            save[name] = control
                            record(
                                "HYBRID_ABLATION_RESULTS",
                                dict(
                                    control=name,
                                    control_threshold=cutoff,
                                    **metrics(y, control, cutoff),
                                ),
                            )
                if b["target"]:
                    record(
                        "PRIOR_SHIFT_ESTIMATION",
                        dict(
                            source_prior=prior,
                            estimate=est,
                            used=stable,
                            **metrics(y, adjusted, t),
                        ),
                    )
                    save["em_probability"] = adjusted
                record(
                    "CLASSIFIER_GATE_RESULTS",
                    dict(
                        **row,
                        feasible=t is not None,
                        gate_pass=passed(row),
                        max_source_recall=choice["max_recall"],
                        rows=len(y),
                        branch_seconds=seconds,
                        fit_seconds=b["seconds"],
                        model_bytes=b["size"],
                        prediction_file=key + ".npz",
                    ),
                )
                if t is not None:
                    h = p >= t
                    save["predicted"] = h
                    if fit is not None:
                        downstream.downstream(risk, y, h, fit, save, record)
                    if stage not in ("gap2", "gap3"):
                        downstream.noise(model, x, y, h, kind, t, seed, record)
                    if stage not in ("gap2", "gap3", "gap4"):
                        downstream.explain(model, x, y, kind, t, seed, save, record)
                np.savez_compressed(predictions / (key + ".npz"), **save)
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(reports / (name + ".csv"), index=False)
    gates = pd.DataFrame(tables["CLASSIFIER_GATE_RESULTS"])
    for name, frame in gates.groupby("protocol"):
        frame.to_csv(reports / (name.upper() + "_HYBRID_RESULTS.csv"), index=False)
    if (reports / "NULLSPACE_PROJECTION_AUDIT.csv").exists():
        proj = pd.read_csv(reports / "NULLSPACE_PROJECTION_AUDIT.csv")
        proj[["bundle", "zero_changes"]].to_csv(
            reports / "ZERO_PRESERVATION_AUDIT.csv", index=False
        )
        proj[
            ["bundle", "source_auc_before", "source_auc_after", "retained_rank"]
        ].to_csv(reports / "CLASS_INFORMATION_PRESERVATION.csv", index=False)
    comparisons(gates, reports)
    audit = dict(
        partitions_checked=True,
        session_disjointness_verified=False,
        target_label_adaptation=False,
        independent_leakage_certification=False,
    )
    (reports / "GAP7_LEAKAGE_AUDIT.json").write_text(json.dumps(audit, indent=2))
    if stage in ("pipeline", "evaluate", "ablations") and "S" in m["protocols"]:
        from .baseline import compare

        compare(out)


def comparisons(gates, reports):
    stats = []
    for cap, group in gates.groupby("cap"):
        for measure in ("roc_auc", "balanced_accuracy", "brier"):
            if measure not in group:
                continue
            wide = group.pivot(
                index=["experiment", "seed"], columns="protocol", values=measure
            )
            for a, b in (
                ("U", "S"),
                ("combined", "S"),
                ("combined", "U"),
                ("S", "F6"),
                ("U", "F6"),
                ("combined", "F6"),
            ):
                if a not in wide or b not in wide:
                    continue
                paired = wide[[a, b]].dropna().groupby(level=0).mean()
                if paired.empty:
                    continue
                diff = paired[a] - paired[b]
                _, lo, hi = bootstrap_ci(diff, n=10000, seed=42)
                stats.append(
                    dict(
                        cap=cap,
                        metric=measure,
                        contrast=a + " vs " + b,
                        lower=lo,
                        upper=hi,
                        worst=diff.min(),
                        **paired_test(paired[a], paired[b]),
                    )
                )
    if stats:
        frame = pd.DataFrame(stats)
        frame["holm"] = holm(frame.p_value)
        frame.to_csv(reports / "STATISTICAL_COMPARISON.csv", index=False)


def verify(out):
    from .verification import replay, downstream_checks, assess

    m = read_manifest(out)
    reports = out / "reports"
    gates = pd.read_csv(
        reports / "CLASSIFIER_GATE_RESULTS.csv", float_precision="round_trip"
    )
    expected = {
        (p, e, s, c)
        for p in m["protocols"]
        for e in PAIRS
        for s in m["seeds"]
        for c in CAPS
    }
    seen = set()
    matched = {}
    for r in gates.itertuples():
        key = r.protocol, r.experiment, r.seed, r.cap
        if key in seen or key not in expected:
            raise ValueError("Unexpected or repeated gate")
        seen.add(key)
        with np.load(out / "predictions" / r.prediction_file) as a:
            p, y, ids = a["probability"], a["labels"], a["rows"]
            if not np.array_equal(matched.setdefault(key[1:3], ids), ids):
                raise ValueError("Unpaired cohort")
            if not (
                len(ids) == len(np.unique(ids)) == len(p) == len(y) == r.rows
                and np.all((p >= 0) & (p <= 1))
            ):
                raise ValueError("Invalid predictions")
            if r.feasible != np.isfinite(r.threshold):
                raise ValueError("Threshold feasibility mismatch")
            if r.feasible and not np.array_equal(a["predicted"], p >= r.threshold):
                raise ValueError("Threshold replay mismatch")
            row = metrics(y, p, r.threshold if r.feasible else None)
            if passed(row) != r.gate_pass or any(
                not np.isclose(getattr(r, k), v, equal_nan=True) for k, v in row.items()
            ):
                raise ValueError("Metric replay mismatch")
    if seen != expected:
        raise ValueError("Incomplete operating-point grid")
    replay(out, m, gates)
    downstream_checks(reports)
    accepted = assess(reports, gates, m)
    lines = [
        "# QACS hybrid exploratory results",
        "",
        "Each arm uses the same held-out rows. Only S is source-only. U and combined use unlabeled adaptation rows.",
        "A missing threshold means source validation could not attain 65% recall under the registered cap. Such rows fail the gate.",
        "",
        "| Protocol | Checks | Feasible | Passed |",
        "|---|---:|---:|---:|",
    ]
    for protocol, g in gates.groupby("protocol"):
        lines.append(
            f"| {protocol} | {len(g)} | {g.feasible.sum()} | {g.gate_pass.sum()} |"
        )
    if (reports / "F6_MATCHED_REFIT.csv").exists():
        baseline = pd.read_csv(
            reports / "F6_MATCHED_REFIT.csv", float_precision="round_trip"
        )
        reference = gates[gates.protocol == "S"].set_index(
            ["experiment", "seed", "cap"]
        )
        if set(reference.index) != set(
            zip(baseline.experiment, baseline.seed, baseline.cap)
        ) or len(reference) != len(baseline):
            raise ValueError("Incomplete matched F6 results")
        for r in baseline.itertuples():
            file = reference.loc[(r.experiment, r.seed, r.cap), "prediction_file"]
            with np.load(out / "predictions" / file) as a, np.load(
                out / "predictions" / r.prediction_file
            ) as f:
                if any(
                    not np.array_equal(a[key], f[key]) for key in ("rows", "labels")
                ):
                    raise ValueError("F6 cohort mismatch")
                values = metrics(
                    f["labels"], f["probability"], r.threshold if r.feasible else None
                )
                if passed(values) != r.gate_pass or any(
                    not np.isclose(getattr(r, k), v, equal_nan=True)
                    for k, v in values.items()
                ):
                    raise ValueError("F6 replay mismatch")
        lines.append(
            f"| F6 matched refit | {len(baseline)} | {baseline.feasible.sum()} | {baseline.gate_pass.sum()} |"
        )
        lines.extend(
            [
                "",
                "The F6 control refits the configured random forest on the same source partitions. It is separate from the 108 hybrid checks.",
            ]
        )
    lines.extend(
        [
            "",
            "## Directional results",
            "",
            "Means below include only feasible source thresholds. A dash indicates no operating point. The final column counts target passes.",
            "",
            "| Arm | Direction | Feasible | Balanced accuracy | Attack recall | FPR | Passed |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for (arm, exp), part in gates.groupby(["protocol", "experiment"]):
        feasible = part[part.feasible]
        values = [
            f"{feasible[k].mean():.1%}" if len(feasible) else "-"
            for k in ("balanced_accuracy", "attack_recall", "fpr")
        ]
        lines.append(
            f"| {arm} | {exp} | {len(feasible)}/{len(part)} | {' | '.join(values)} | {part.gate_pass.sum()} |"
        )
    lines += [
        "",
        f"Partition row limit is {m['row_limit_per_partition'] or 'unlimited'}.",
        "Byte equivalence and session-level disjointness are unresolved. CIC Monday only supports frozen FPR verification.",
        "Downstream analyses require feasible thresholds. Duration noise is a negative control. Cross-benchmark SHAP alone cannot certify H5.",
        "Directional intervals resample paired direction means. The six directions share three datasets, limiting inference.",
        "See SCIENTIFIC_GATES.csv for the status of each gate.",
        "**Scientific acceptance is unverified.**"
        if not accepted
        else "**All registered checks passed.**",
    ]
    (reports / "HYBRID_SCIENTIFIC_REPORT.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("\n".join(lines))
    return accepted
