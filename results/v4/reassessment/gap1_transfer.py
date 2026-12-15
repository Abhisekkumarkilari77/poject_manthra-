"""Retrospective H1. Pair each target with its own forest's source holdout."""
from common import G1, FIG, ROOT, KEY, require, complete, read, table, sha, compare
from inference import exact, holm, directional, independent_enumeration
import pandas as pd
import numpy as np
from scipy import stats


def validate_binding(r):
    control = "WITHIN_" + (
        r.experiment if r.experiment in ("E1", "E3") else r.source.upper()
    )
    require(r.control_id == control, "Swapped control " + r.experiment)
    require(sha(ROOT / r.model_path) == r.model_sha256, "Wrong forest " + r.experiment)


def historical():
    directory = G1 / "tables"
    x = pd.read_csv(directory / "gap1_6dir_results.csv")
    w = pd.read_csv(directory / "gap1_within_results.csv")
    avg = x.groupby(["experiment", "source", "target"]).macro_f1.mean().reset_index()
    avg["ctrl"] = avg.source.map(w.groupby("source").macro_f1.mean())
    # Reconstruct the old source-only overwrite solely for the historical table.
    last = w.drop_duplicates(["source", "seed"], keep="last")
    old = x.merge(
        last[["source", "seed", "macro_f1"]].rename(columns={"macro_f1": "ctrl"}),
        on=["source", "seed"],
        validate="many_to_one",
    )
    rows = []
    for level, data in (
        ("direction_means_6pairs", avg),
        ("seed_level_18runs_exploratory", old),
    ):
        d = data.macro_f1 - data.ctrl
        stat, p = stats.wilcoxon(d, alternative="less")
        rows.append(
            dict(
                test_level=level,
                n_pairs=len(d),
                mean_within_macro_f1=data.ctrl.mean(),
                mean_cross_macro_f1=data.macro_f1.mean(),
                mean_diff=d.mean(),
                wilcoxon_stat=stat,
                p_raw=p,
            )
        )
    old = holm(pd.DataFrame(rows), 2)
    compare(old, directory / "h1_6dir_statistical_results.csv", ["test_level"])
    table("h1_v3_reproduction", old)


def run():
    inv = complete(read("run_inventory"))
    for r in inv.itertuples():
        validate_binding(r)
    pairs = inv[
        KEY
        + [
            "source",
            "target",
            "control_id",
            "control_path",
            "model_sha256",
            "threshold",
            "within",
            "cross",
        ]
    ].copy()
    pairs["effect"] = pairs.cross - pairs.within
    table("h1_pairs", pairs)
    dm = (
        pairs.groupby(["experiment", "source", "target"])[["within", "cross", "effect"]]
        .mean()
        .reset_index()
    )
    x = dm.effect.to_numpy()
    dm["mean_excluding_direction"] = (x.sum() - x) / (len(x) - 1)
    table("h1_directions", dm)
    test = holm(pd.DataFrame([directional(pairs, "H1")]), 1)
    require(
        test.iloc[0].p_raw
        == independent_enumeration(x)
        == stats.wilcoxon(x, method="exact").pvalue,
        "Exact signed ranks",
    )
    table("h1_tests", test)
    src = dm.groupby("source").effect.mean()
    other = []
    for name, values, tail in (
        ("matched_direction_sensitivity", x, "less"),
        ("shared_source", src.to_numpy(), "two-sided"),
        ("run_exploratory", pairs.effect.to_numpy(), "two-sided"),
    ):
        w, p = exact(values, tail)
        other.append(
            dict(
                analysis=name,
                units=len(values),
                mean_effect=values.mean(),
                tail=tail,
                stat=w,
                p_raw=p,
            )
        )
    table("h1_sensitivity", other)
    table("h1_sources", src.reset_index())
    historical()
    from plots import transfer

    transfer(dm)
    print(test.to_string(index=False))
