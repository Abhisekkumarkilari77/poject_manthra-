"""Generate label-free masks first. Compare matched counts and realized thresholds separately."""
from .base import (
    D,
    T,
    KEY,
    LEVELS,
    MAN,
    check,
    arrays,
    table,
    unique,
    read,
    sid,
    uid,
    sha,
    digest,
    rank,
    accept,
    target_y,
    signals,
    rates,
    tie_keys,
    token,
    signature,
    stamp,
    intact,
    save,
    js,
)
from .models import scores, eval_dir
from .fusion import compute, policies, directory, source_models, require_fusion
import numpy as np
import pandas as pd

CONTROLS = ("A7", "U", "D", "V")
H2_LEVELS = D["historical_families"]["H2"]["levels_percent"]
MODES = ("matched", "source_frozen", "target_quantile")


def mask_name(method, level, mode="matched", salt="primary"):
    return f"{method}_{level}_{mode}_{salt}"


def masks(q, hard, tie, levels):
    order = rank(q, hard, tie)
    values = q[order]
    for level in levels:
        m = accept(order, len(q), level)
        cutoff = values[len(q) * level // 100 - 1] if m is not None else None
        ties = (
            int(
                np.searchsorted(values, cutoff, "right")
                - np.searchsorted(values, cutoff)
            )
            if m is not None
            else 0
        )
        yield level, m, cutoff, ties


def build(r, s, p, model, arm):
    cut = model["threshold"]
    pred = p >= cut
    ids = np.arange(len(p))
    hard = s["hard_invalid"]
    ties = {
        salt: tie_keys(ids, r.feature_digest, r.seed, salt) for salt in D["tie_salts"]
    }
    a = compute(model, s, p)
    a["prob"] = p
    risks = policies(
        a,
        pred,
        model["chosen"],
        tie_keys(ids, r.feature_digest, r.seed, "random") / float(2**64),
    )
    packed = dict(
        row_id=ids.astype(np.int32),
        prediction=np.packbits(pred),
        mandatory=np.packbits(hard),
    )
    rows = []
    diag = []
    key = dict(
        experiment=r.experiment,
        seed=r.seed,
        arm=arm,
        chosen=model["chosen"],
        source_id=sid(r),
        target_digest=r.target_digest,
        mandatory=int(hard.sum()),
        max_coverage=float((~hard).mean()),
    )

    def add(mode, method, salt, level, m, tau, boundary):
        name = mask_name(method, level, mode, salt)
        if m is not None:
            if mode != "ungated":
                check(not m[hard].any(), "Mandatory referral bypass")
            packed[name] = np.packbits(m)
        rows.append(
            dict(
                **key,
                method=method,
                salt=salt,
                mode=mode,
                level=level,
                tau=tau,
                boundary_ties=boundary,
                mask=name,
                mask_hash=digest(packed[name]) if m is not None else "infeasible",
            )
        )

    add("ungated", "base", "primary", 100, np.ones(len(pred), bool), None, 0)
    for method, q in risks.items():
        ok = ~hard & np.isfinite(q)
        z = q[ok]
        distinct = len(np.unique(z))
        diag.append(
            dict(
                **key,
                method=method,
                distinct=distinct,
                minimum=z.min() if len(z) else None,
                maximum=z.max() if len(z) else None,
                at_zero=(z == 0).sum(),
                at_one=(z == 1).sum(),
                missing=(~np.isfinite(q)).sum(),
                duplicate_groups=len(ids) - len(np.unique(s["group"]))
                if method == "D"
                else None,
                tie_control=distinct <= 1,
                score_hash=digest(q),
            )
        )
        historical = arm == "R0" and method in CONTROLS
        for salt in D["tie_salts"] if historical else ["primary"]:
            for level, m, tau, n in masks(
                q, hard, ties[salt], H2_LEVELS if historical else LEVELS
            ):
                add("matched", method, salt, level, m, tau, n)
        if not len(z):
            quantiles = [np.nan] * len(LEVELS)
        else:
            quantiles = np.quantile(z, np.array(LEVELS) / 100)
        for lvl, qt in zip(LEVELS, quantiles):
            for mode, tau in (
                ("source_frozen", model["tau"][method][str(lvl)]),
                ("target_quantile", qt),
            ):
                add(
                    mode,
                    method,
                    "primary",
                    lvl,
                    ok & (q <= tau),
                    tau,
                    int((z == tau).sum()),
                )
    return packed, rows, diag


def run_one(r, arm):
    root = eval_dir(r, arm)
    model = directory(r, arm)
    marker = root / "policy.json"
    path = root / "masks.npz"
    ident = token(
        signature("referral", "fusion"),
        sha(MAN / "fusion.json"),
        sha(model),
        sha(root / "decision.json"),
        r.cache_sha256,
    )
    if not intact(marker, ident):
        s = signals(r, "target")
        p = np.asarray(scores(r, arm, "target"), float)
        locked = js(root / "decision.json")
        check(
            digest(p) == locked["probabilities"]
            and digest(p >= locked["threshold"]) == locked["prediction"],
            "Classifier drift",
        )
        packed, rows, diag = build(r, s, p, js(model), arm)
        arrays(path, **packed)
        save(
            root / "before_labels.json",
            dict(masks=sha(path), scores=diag, prediction=locked["prediction"]),
        )
        y = target_y(r)
        pred = np.unpackbits(packed["prediction"], count=len(y)).astype(bool)
        for row in rows:
            m = packed.get(row["mask"])
            row.update(
                rates(
                    y,
                    pred,
                    np.unpackbits(m, count=len(y)).astype(bool)
                    if m is not None
                    else None,
                )
            )
        with_csv(root / "performance.csv", rows)
        stamp(
            marker, ident, [path, root / "performance.csv", root / "before_labels.json"]
        )
    return (
        pd.read_csv(root / "performance.csv"),
        js(root / "before_labels.json")["scores"],
        marker,
    )


def with_csv(file, rows):
    from .base import atomic

    with atomic(file) as tmp:
        pd.DataFrame(rows).to_csv(tmp, index=False, lineterminator="\n")


def frontier(df):
    labels = pd.Series(False, index=df.index)
    for _, g in df.groupby(KEY + ["arm", "level"]):
        x = g[
            ["overall_auto_attack_recall", "fpr_accepted", "selective_risk"]
        ].to_numpy() * [-1, 1, 1]
        for idx, row in zip(g.index, x):
            labels[idx] = (
                np.isfinite(row).all()
                and not ((x <= row).all(axis=1) & (x < row).any(axis=1)).any()
            )
    return labels


def run():
    require_fusion()
    frames = []
    diag = []
    files = []
    for cohort, arm in source_models():
        for r in cohort:
            frame, signals_diag, marker = run_one(r, arm)
            files.append(marker)
            frames.append(frame)
            diag.extend(signals_diag)
            print("Policy", uid(r), arm, flush=True)
    all_rows = pd.concat(frames, ignore_index=True)
    unique(all_rows, KEY + ["arm", "mask"])

    def output(name, df):
        table(name, df)
        files.append(T / (name + ".csv"))

    output("signal_diagnostics", diag)
    batch = all_rows[all_rows["mode"] == "matched"]
    repeated = batch[(batch.arm == "R0") & batch.method.isin(CONTROLS)]
    output("tie_sensitivity", repeated)
    for mode in MODES[1:]:
        output(mode, all_rows[all_rows["mode"] == mode])
    primary = batch[batch.salt == "primary"].copy()
    output(
        "fusion_ablation",
        primary[primary.method.isin([*CONTROLS, "UD", "marginD", "margin"])],
    )
    primary["non_dominated"] = frontier(primary)
    output("policy_frontier", primary)
    output(
        "attack_dispositions",
        pd.concat(
            [all_rows[all_rows["mode"] == "ungated"], primary], ignore_index=True
        ),
    )
    output(
        "review_capacity",
        all_rows[all_rows.salt == "primary"][
            KEY
            + [
                "arm",
                "method",
                "mode",
                "level",
                "n_total",
                "n_accepted",
                "mandatory",
                "n_inspect",
                "coverage",
                "max_coverage",
                "reviews_per_1000",
                "alerts_per_1000",
                "reason",
            ]
        ],
    )
    stamp(
        MAN / "referral.json",
        token(signature("referral"), sha(MAN / "fusion.json")),
        files,
    )
    print("Policy comparisons", len(all_rows), flush=True)


def require_referral():
    require_fusion()
    check(
        intact(
            MAN / "referral.json",
            token(signature("referral"), sha(MAN / "fusion.json")),
        ),
        "Rerun referral",
    )
