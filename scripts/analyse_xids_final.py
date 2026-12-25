"""Judge G5, G9 and G11 from results/xids/final with the limits in configs/xids_final.yaml. Written before the holdout was opened.

    python scripts/analyse_xids_final.py    # writes verdict.csv, statistics.csv and the summary tables

A run is one training seed. Seeds share one data pool, so seed intervals describe training and sampling variation only.
"""
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from src.xids.final import CFG, OUT  # noqa: E402

WITHIN = ["E01", "E02"]


def interval(d):
    d = np.asarray(d, float)
    half = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean() - half, d.mean() + half


def sign_flip(d):
    """Exact two-sided paired permutation test. The smallest possible p with six seeds is 0.031."""
    d = np.asarray(d, float)
    all_means = np.abs([np.mean(d * s) for s in itertools.product((1, -1), repeat=len(d))])
    return float((all_means >= abs(d.mean()) - 1e-12).mean())


def holm(p):
    p = np.asarray(p, float)
    order, out, top = np.argsort(p), np.empty(len(p)), 0.0
    for i, k in enumerate(order):
        top = max(top, min(1.0, (len(p) - i) * p[k]))
        out[k] = top
    return out


def strongest(r):
    """Lower of the score-guided and decision-only attack at 200 queries, per run."""
    r = r[(r["queries"] == 200) & r.attack.isin(["score", "decision"])]
    return r.groupby(["experiment", "model", "strength", "seed"])[["recall_before", "recall_after"]].min().reset_index()


def main():
    chosen = json.loads((OUT / "frozen.json").read_text())["selected"]
    clean, robust, g5, pairs = (pd.read_csv(OUT / f"final_{n}.csv") for n in ("clean", "robust", "g5", "pairs"))
    seeds = CFG["seeds"]["approved"] + CFG["seeds"]["confirmation"]
    f1 = clean.pivot_table(index=["experiment", "seed"], columns="model", values="macro_f1")
    worst = strongest(robust)
    worst.to_csv(OUT / "summary_strongest_attack.csv", index=False)
    verdict, tests = [], []

    def judge(gap, item, expected, values, limit, at_least):
        assert len(values) == len(seeds)
        low, high = interval(values)
        actual = float(np.mean(values))
        verdict.append(dict(gap=gap, item=item, expected=expected, actual=actual, seed_low=low, seed_high=high, limit=limit,
                            difference=actual - limit, passed=actual >= limit if at_least else actual <= limit,
                            seeds_passing=int(sum(v >= limit if at_least else v <= limit for v in values)), seeds=len(values),
                            new_seeds_mean=float(np.mean(values[-len(CFG["seeds"]["confirmation"]):]))))

    def compare(family, exp, a, b, measure, x, y):
        d = np.asarray(x) - np.asarray(y)
        low, high = interval(d)
        tests.append(dict(family=family, experiment=exp, a=a, b=b, measure=measure, mean_a=np.mean(x), mean_b=np.mean(y), difference=d.mean(),
                          seed_low=low, seed_high=high, p=sign_flip(d)))

    a = CFG["g5"]["accept"]
    for (exp, det), t in g5[g5.signal == "strength"].groupby(["experiment", "detector"]):
        t = t.set_index("seed").loc[seeds]
        judge("G5", f"{exp} {det}: wrong decisions flagged", ">= 0.80", t.flagged_wrong.to_numpy(), a["flagged_wrong_min"], True)
        judge("G5", f"{exp} {det}: correct decisions flagged", "<= 0.20", t.flagged_correct.to_numpy(), a["flagged_correct_max"], False)
        judge("G5", f"{exp} {det}: error-detection AUROC", ">= 0.80", t.auroc.to_numpy(), a["auroc_min"], True)
    for (exp, det), t in g5.groupby(["experiment", "detector"]):
        w = t.pivot(index="seed", columns="signal", values="auroc").loc[seeds]
        for other in ("entropy", "margin", "novelty", "disagreement"):
            compare("G5 AUROC", exp, f"strength ({det})", other, "AUROC", w["strength"], w[other])

    a, s = CFG["g9"]["accept"], CFG["g9"]["attack"]["strength"]
    r = worst[worst.strength == s].pivot_table(index=["experiment", "seed"], columns="model", values="recall_after")
    for exp in WITHIN:
        judge("G9", f"{exp} {chosen['g9']}: recall after the strongest attack", ">= 0.70", r.loc[exp].loc[seeds, chosen["g9"]].to_numpy(), a["recall_after_min"], True)
        judge("G9", f"{exp} {chosen['g9']}: macro-F1 drop from net_full", "<= 0.01", (f1.loc[exp]["net_full"] - f1.loc[exp][chosen["g9"]]).loc[seeds].to_numpy(),
              a["clean_macro_f1_drop_max"], False)
    for exp in CFG["experiments"]:
        for other in ("net_full", "net_base", "lightgbm", "monotone_lgbm", "net_full_long"):
            compare("G9 recall after attack", exp, chosen["g9"], other, "recall", r.loc[exp][chosen["g9"]].loc[seeds], r.loc[exp][other].loc[seeds])

    a = CFG["g11"]["accept"]
    for exp in CFG["experiments"]:
        gain = (f1.loc[exp][chosen["g11"]] - f1.loc[exp]["net_base"]).loc[seeds].to_numpy()
        if exp in WITHIN:
            judge("G11", f"{exp} {chosen['g11']}: macro-F1 loss from net_base", "<= 0.01", -gain, a["within_loss_max"], False)
        else:
            judge("G11", f"{exp} {chosen['g11']}: macro-F1 gain over net_base", ">= 0.01", gain, a["cross_gain_min"], True)
        for name in dict.fromkeys(["net_full", chosen["g11"], *CFG["g11"]["candidates"], "net_base_long"]):
            compare("G11 macro-F1", exp, name, "net_base", "macro-F1", f1.loc[exp][name].loc[seeds], f1.loc[exp]["net_base"].loc[seeds])

    for exp in CFG["experiments"]:
        compare("Longer training control", exp, chosen["g11"], "net_base_long", "macro-F1", f1.loc[exp][chosen["g11"]].loc[seeds], f1.loc[exp]["net_base_long"].loc[seeds])

    v, t = pd.DataFrame(verdict), pd.DataFrame(tests)
    t["p_holm"] = np.concatenate([holm(g.p) for _, g in t.groupby("family", sort=False)])
    v.to_csv(OUT / "verdict.csv", index=False)
    t.to_csv(OUT / "statistics.csv", index=False)
    clean.groupby(["experiment", "model"]).mean(numeric_only=True).drop(columns="seed").reset_index().to_csv(OUT / "summary_clean.csv", index=False)
    g5.groupby(["experiment", "detector", "signal"]).mean(numeric_only=True).drop(columns="seed").reset_index().to_csv(OUT / "summary_g5.csv", index=False)
    pairs.assign(better=pairs.ci_low > 0, worse=pairs.ci_high < 0).groupby(["model", "reference", "experiment"]).agg(
        difference=("difference", "mean"), better=("better", "sum"), worse=("worse", "sum"), runs=("seed", "size")).reset_index().to_csv(OUT / "summary_pairs.csv", index=False)
    print(v.round(3).to_string())
    print("\nAll limits met:", v.groupby("gap").passed.all().to_dict())


if __name__ == "__main__":
    main()
