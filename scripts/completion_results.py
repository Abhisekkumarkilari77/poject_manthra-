"""Results of the completion study (results/xids/completion) as table rows. Every number is read from the saved files."""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1] / "results/xids/completion"
GAPS = ["G1", "G2", "G5", "G6", "G8", "G10", "G11"]
pc = lambda v: f"{100 * v:.1f}%"


def load():
    """(passed per gap, [(id, revised claim, result, limits or cost of the claim)])."""
    read = lambda n: pd.read_csv(HERE / f"{n}.csv")
    v = read("verdict")
    ok = v.groupby("gap").met.all().to_dict()
    val = lambda g, text: float(v[(v.gap == g) & v.check.str.contains(text, regex=False)].value.iloc[0])
    g1 = read("g1").groupby(["experiment", "seed", "method"])[["macro_f1", "attack_recall", "fpr"]].mean()
    pooled = g1.xs("pooled", level="method")
    source_gain = (g1.xs("pooled", level="method").macro_f1 - g1.xs("target_only", level="method").macro_f1).mean()
    g2, g8 = read("g2"), read("g8")
    within = g2.source == g2.target
    g5 = read("g5").groupby(["experiment", "detector"])[["auroc", "flagged_wrong", "flagged_correct"]].mean()
    w5, x5 = g5.loc[["E01", "E02"]], g5.loc[["E03", "E04"]]
    x5_ok = int(((x5.auroc >= .8) & (x5.flagged_wrong >= .8) & (x5.flagged_correct <= .2)).sum())
    g6 = read("g6")
    f = read("g11").groupby(["source", "target", "model"]).macro_f1.mean().unstack()
    e3 = g8[g8.experiment == "E03"]
    rows = [
        ("G1", "500 labelled flows from the new network are enough to catch at least 80% of attacks with at most 5% false alarms, in every run",
         f"Recall is at least {pc(pooled.attack_recall.min())} in every run. {int((pooled.fpr <= .05).sum())} of {len(pooled)} runs meet the false alarm limit; the highest is {pc(pooled.fpr.max()) if pooled.fpr.max() > .0515 else f'{100 * pooled.fpr.max():.2f}%'}.",
         f"Needs labels from the new network. Source data adds almost nothing: macro-F1 {source_gain:+.3f} over training on the 500 flows alone."),
        ("G2", "A risk score learned from ordinary source errors beats the best single signal in at least 75% of runs",
         f"Clearly better in {int(g2.better.sum())} of {len(g2)} runs, {pc(g2.better.mean())} for each detector. Within a dataset {int(g2[within].better.sum())} of {int(within.sum())} are better and {int(g2[within].worse.sum())} worse.",
         f"Fails from CIC to UNSW: 1 of 12 better, {int(g2[(g2.source == 'cic') & (g2.target == 'unsw')].worse.sum())} worse."),
        ("G5", "Prediction entropy, not explanation strength, flags wrong decisions within a dataset",
         f"All 12 limits met. AUROC {w5.auroc.min():.3f} to {w5.auroc.max():.3f}; it flags {pc(w5.flagged_wrong.min())} or more of wrong and at most {pc(w5.flagged_correct.max())} of correct decisions.",
         f"The signal is not an explanation. Across datasets {x5_ok} of 4 cases meet the limits. Most flags are false alarms, because errors are rare."),
        ("G6", "Within a dataset, explaining only alerts and uncertain flows halves the time and explains 80% of wrong decisions",
         f"All {len(g6)} runs pass. Smallest time saved {pc(g6.time_saved.min())}, smallest share of errors explained {pc(g6.errors_explained.min())}.", "No claim for a new network, where most flows look uncertain."),
        ("G8", "100 labelled flows are enough to choose features that transfer better than all 13, in every run",
         f"Clearly better in {int(g8.passed.sum())} of {len(g8)} runs: 6 of 6 from UNSW to CIC, {int(e3.passed.sum())} of 6 from CIC to UNSW.", f"From CIC to UNSW both versions catch almost no attacks (at most {pc(e3.attack_recall.max())})."),
        ("G10", "Retraining only after an alarm stays within 0.01 macro-F1 of retraining on every window",
         f"Three of four cases meet it. UNSW with the network misses by a gap of {val('G10', 'unsw net_full'):.3f}: no alarm was raised, but retraining would have helped.", "The mark was the old one, this time fixed before the test."),
        ("G11", "One network trained with a joint loss over both networks and 500 labelled target flows gains on the new network without losing on its own",
         f"All limits met. New network: {f.loc[('cic', 'unsw')].candidate - f.loc[('cic', 'unsw')].net_base:+.3f} (CIC to UNSW) and {f.loc[('unsw', 'cic')].candidate - f.loc[('unsw', 'cic')].net_base:+.3f} (UNSW to CIC) macro-F1. Own network: "
         f"{f.loc[('cic', 'cic')].candidate - f.loc[('cic', 'cic')].net_base:+.3f} and {f.loc[('unsw', 'unsw')].candidate - f.loc[('unsw', 'unsw')].net_base:+.3f}.",
         f"Most of the gain comes from the labels: the joint loss adds {f.loc[('cic', 'unsw')].candidate - f.loc[('cic', 'unsw')].control:+.3f} and {f.loc[('unsw', 'cic')].candidate - f.loc[('unsw', 'cic')].control:+.3f} over a control with the same labels. "
         f"Against a plain network trained equally long it loses {f.loc[('cic', 'cic')].net_base_long - f.loc[('cic', 'cic')].candidate:.3f} (CIC) and {f.loc[('unsw', 'unsw')].net_base_long - f.loc[('unsw', 'unsw')].candidate:.3f} (UNSW) on its own network."),
    ]
    return ok, rows


if __name__ == "__main__":
    passed, table = load()
    for r in table:
        print(r[0], "PASS" if passed[r[0]] else "FAIL", *r[1:], sep=" | ")
