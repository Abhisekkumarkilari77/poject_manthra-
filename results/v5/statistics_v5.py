"""Historical family replay and separate retrospective effect estimates."""
from .base import (
    D,
    P,
    T,
    V4,
    OUT,
    MAN,
    KEY,
    LEVELS,
    uid,
    sid,
    read,
    js,
    table,
    check,
    unique,
    signals,
    target_y,
    inventory,
    token,
    signature,
    sha,
    stamp,
    intact,
)
from .models import eval_dir
from .referral import require_referral, mask_name
import numpy as np
import pandas as pd
from scipy.stats import rankdata

EXPS = list(D["directions"])
METRICS = [
    "overall_auto_attack_recall",
    "fpr_accepted",
    "overall_auto_fpr",
    "selective_risk",
    "coverage",
]


def signed(x, two=False):
    d = np.round(np.asarray(x, float), 12)
    check(np.isfinite(d).all(), "Nonfinite effects")
    d = d[d != 0]
    if not len(d):
        return 1.0
    ranks = rankdata(abs(d))
    observed = ranks[d > 0].sum()
    check(len(d) <= 16, "Enumeration restricted to small historical samples")
    draws = ((np.arange(2 ** len(d))[:, None] >> np.arange(len(d))) & 1) @ ranks
    greater = (draws >= observed).mean()
    return min(1.0, 2 * min(greater, (draws <= observed).mean())) if two else greater


def holm(raw):
    p = np.asarray(raw, float)
    order = np.argsort(p)
    result = np.empty_like(p)
    result[order] = np.minimum(
        1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    )
    return result


def directions(series):
    g = series.groupby(level="experiment")
    check((g.count() == 3).all() and len(g) == 6, "Incomplete contrasts")
    return g.mean().loc[EXPS].to_numpy()


def replay():
    c = read("classifier_comparison")
    base = unique(c[c.arm == "R0"], KEY)
    tie = read("tie_sensitivity")
    h2 = tie[tie.salt == "primary"].pivot(
        index=KEY, columns=["level", "method"], values="selective_risk"
    )
    old = read("matched_workload", V4 / "tables")
    old = unique(
        old[(old.method == "qacs_original") & (old.protocol == "B_fixed_ranking")],
        KEY + ["level"],
    )
    ung = unique(read("h3_rf_baseline", V4 / "tables"), KEY)
    corrected = unique(read("baseline_replay"), KEY + ["level"])
    np.testing.assert_allclose(ung.fpr_accepted, base.fpr, atol=1e-10)
    np.testing.assert_allclose(ung.selective_risk, 1 - base.accuracy, atol=1e-10)
    groups = []
    for family, file in (
        ("H1", "h1_tests"),
        ("H2", "h2_primary_12"),
        ("H3", "h3_primary_6"),
        ("H3_corrected", "h3_recalibrated_sensitivity"),
    ):
        ref = read(file, V4 / "tables")
        rows = []
        for a in ref.itertuples():
            lvl = getattr(a, "level", 100)
            endpoint = getattr(
                a, "endpoint", "selective_risk" if family == "H2" else "macro_f1"
            )
            if family == "H1":
                diff = base.transfer_delta
            elif family == "H2":
                single = a.baseline.split("_")[1]
                diff = h2[lvl, single] - h2[lvl, "A7"]
            else:
                cohort = old if family == "H3" else corrected
                diff = ung[endpoint] - cohort.xs(lvl, level="level")[endpoint]
            x = directions(diff)
            np.testing.assert_allclose(
                x, [getattr(a, k) for k in EXPS], atol=1e-10, rtol=0
            )
            rows.append(
                dict(
                    family=family,
                    endpoint=endpoint,
                    level=lvl,
                    baseline=getattr(
                        a, "baseline", "source" if family == "H1" else "ungated"
                    ),
                    effect_pp=x.mean() * 100,
                    p_raw=signed(x, family == "H1"),
                    nonzero=(x.round(12) != 0).sum(),
                    **{k: v for k, v in zip(EXPS, x)}
                )
            )
        frame = pd.DataFrame(rows)
        frame["p_holm"] = holm(frame.p_raw)
        np.testing.assert_allclose(
            frame[["p_raw", "p_holm"]], ref[["p_raw", "p_holm"]], atol=1e-12, rtol=0
        )
        frame["criterion_met"] = frame.p_holm < D["alpha"]
        if family == "H3_corrected":
            table("corrected_h3", frame)
        else:
            groups.append(frame)
    result = table("historical_verification", pd.concat(groups, ignore_index=True))
    check(len(result) == 19, "Historical family sizes")
    contrasts = []
    for salt, frame in tie.groupby("salt"):
        for level, group in frame.groupby("level"):
            d = group.pivot(index=KEY, columns="method", values="selective_risk")
            for single in "UDV":
                contrasts.append(
                    dict(
                        salt=salt,
                        level=level,
                        single=single,
                        effect_pp=100 * directions(d[single] - d.A7).mean(),
                    )
                )
    z = pd.DataFrame(contrasts)
    z["sign_reversal"] = z.groupby(["level", "single"]).effect_pp.transform(
        lambda x: x.min() < 0 < x.max()
    )
    table("tie_reversals", z)


def selected(df, selection):
    return df[df.arm == df.source_id.map({k: v["arm"] for k, v in selection.items()})]


def summary():
    selection = js(MAN / "selection_log.json")
    perf = read("attack_dispositions")
    frames = []
    for name, df in (
        ("matched", perf),
        ("source_frozen", read("source_frozen")),
        ("target_quantile", read("target_quantile")),
    ):
        for model, sub in (
            ("R0", df[df.arm == "R0"]),
            ("source_choice", selected(df, selection)),
        ):
            z = (
                sub[sub.level >= 70]
                .groupby(["method", "level", "experiment"], as_index=False)[METRICS]
                .mean()
            )
            frames.append(z.assign(classifier=model, protocol=name))
    bydir = table("policy_by_direction", pd.concat(frames, ignore_index=True))
    tab = table(
        "policy_summary",
        bydir.groupby(["protocol", "classifier", "level", "method"], as_index=False)[
            METRICS
        ].mean(),
    )
    report = tab[
        (tab.protocol == "matched")
        & (tab.level == 80)
        & tab.method.isin(["A7", "protect0", "protect0.25", "protect0.5", "protect1"])
    ]
    print(report.to_string(index=False), flush=True)
    ref = unique(
        perf[(perf.arm == "R0") & (perf.method == "A7") & (perf.level == 80)], KEY
    )
    rows = []
    for method in ["A7", "protect0", "protect0.25", "protect0.5", "protect1"]:
        v = unique(
            selected(perf[(perf.method == method) & (perf.level == 80)], selection), KEY
        )
        check((v.n_accepted == ref.n_accepted).all(), "Mismatched coverage")
        for k in METRICS[:-1]:
            x = directions(v[k] - ref[k]) * 100
            rows.append(
                dict(
                    policy=method,
                    endpoint=k,
                    effect_pp=x.mean(),
                    worst_pp=x.min() if k == METRICS[0] else x.max(),
                    **dict(zip(EXPS, x))
                )
            )
    table("policy_deltas", rows)


def auto(r, arm, method):
    with np.load(eval_dir(r, arm) / "masks.npz") as z:
        return np.unpackbits(
            z["prediction"] & z[mask_name(method, 80)], count=r.target_rows
        ).astype(np.int16)


def intervals():
    # Group identical vectors of contributions. A multinomial over their multiplicities
    # gives the exact group bootstrap with no draws-by-rows matrix.
    setting = P["execution"]
    n = setting["group_bootstrap_draws"]
    rng = np.random.default_rng(setting["bootstrap_seed"])
    selection = js(MAN / "selection_log.json")
    draws = np.zeros((n, 4))
    point = np.zeros(4)
    methods = ["protect0", "protect0.25", "protect0.5", "protect1"]
    for _, group in inventory().groupby("target"):
        vectors = []
        labels = []
        for sd, block in group.groupby("target_digest"):
            r = next(block.itertuples())
            s = signals(r, "target")
            y = target_y(r).astype(bool)
            groups, inv = np.unique(s["group"][y], return_inverse=True)
            labels.append(groups)
            columns = [np.bincount(inv)]
            effects = np.zeros((len(y), len(methods)), np.int16)
            for v in block.itertuples():
                base = auto(v, "R0", "A7")
                arm = selection[sid(v)]["arm"]
                for i, m in enumerate(methods):
                    effects[:, i] += auto(v, arm, m) - base
            columns.extend(np.bincount(inv, weights=col[y]) for col in effects.T)
            vectors.append(np.column_stack(columns))
        joint, inv = np.unique(np.concatenate(labels), return_inverse=True)
        contrib = np.zeros((len(joint), len(methods + ["den"]) * len(vectors)))
        start = 0
        for i, a in enumerate(vectors):
            contrib[inv[start : start + len(a)], 5 * i : 5 * i + 5] = a
            start += len(a)
        unique_rows, freq = np.unique(contrib, axis=0, return_counts=True)
        simulated = rng.multinomial(len(joint), freq / freq.sum(), size=n) @ unique_rows
        for j in range(0, contrib.shape[1], 5):
            obs = contrib[:, j : j + 5].sum(axis=0)
            point += obs[1:] / obs[0] / 18
            with np.errstate(invalid="ignore", divide="ignore"):
                draws += simulated[:, j + 1 : j + 5] / simulated[:, j, None] / 18
    rows = []
    for i, m in enumerate(methods):
        low, high = np.nanquantile(draws[:, i], [0.025, 0.975])
        rows.append(
            dict(
                policy=m,
                level=80,
                comparator="R0_A7",
                endpoint="automatic_attack_recall",
                scope="conditional on observed benchmarks and frozen masks",
                effect_pp=100 * point[i],
                lo_pp=100 * low,
                hi_pp=100 * high,
                valid=np.isfinite(draws[:, i]).sum(),
                draws=n,
            )
        )
    observed = read("policy_deltas")
    np.testing.assert_allclose(
        observed[
            (observed.endpoint == METRICS[0]) & (observed.policy != "A7")
        ].effect_pp,
        point * 100,
        atol=1e-10,
    )
    table("conditional_intervals", rows)


def run():
    require_referral()
    replay()
    summary()
    intervals()
    names = "historical_verification corrected_h3 tie_reversals policy_by_direction policy_summary policy_deltas conditional_intervals"
    stamp(
        MAN / "statistics.json",
        token(signature("statistics_v5"), sha(MAN / "referral.json")),
        [T / (k + ".csv") for k in names.split()],
    )
