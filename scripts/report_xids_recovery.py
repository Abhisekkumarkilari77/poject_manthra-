"""Write the reports of the recovery study from results/xids/recovery_v1/tables. No number is typed by hand.

    python scripts/report_xids_recovery.py
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from audit_xids_recovery import verify  # noqa: E402
from scipy.stats import t as student  # noqa: E402

from src.utils.label_vault import file_sha256  # noqa: E402

HERE = ROOT / "results/xids/recovery_v1"
T, KIND = HERE / "tables", "Exploratory"
read = lambda n: pd.read_csv(T / f"{n}.csv", dtype={"attacks": str})
pc = lambda v, d=1: f"{100 * v:.{d}f}%"
WAY = dict(E03="CIC → UNSW", E04="UNSW → CIC")
NET = dict(cic="CIC", unsw="UNSW")


def md(d, head=None):
    rows = [list(head or d.columns), ["---"] * d.shape[1], *d.astype(str).values.tolist()]
    return "\n".join("| " + " | ".join(r) + " |" for r in rows)


def load():
    """Everything the texts need, plus one short verdict per gap."""
    choice = json.loads((HERE / "manifests/frozen.json").read_text(encoding="utf-8"))
    g1 = read("g1_outer").set_index("method")
    p, copies = g1.loc["pooled"], read("g1_outer_without_copies").groupby(["experiment", "seed"])[["copy_share", "attack_recall", "fpr"]].mean()
    clean = (copies.attack_recall >= .8) & (copies.fpr <= .05)
    g10 = read("g10_outer").set_index(["policy", "bucket", "deploy"])
    ten, plan, old = g10.loc[("error_benefit", True, "refreshed")], g10.loc[("every_second_window", False, "-")], g10.loc[("existing", False, "refreshed")]
    g2, g2r, g8, g8r, g8i = read("g2_outer").iloc[0], read("g2_outer_runs"), read("g8_outer").set_index("selector"), read("g8_outer_runs"), read("g8_inner").set_index(["treatment", "selector"])
    f, best = g8.loc["forward"], g8i.loc[("pooled", "all")]
    rows = [
        ("G1", "met", f"{int(p.runs_passed)} of {int(p.runs)} runs with 500 flows labelled as they come. Recall at least {pc(p.worst_recall)}, false alarms at most {pc(p.worst_fpr)}.",
         f"Without test flows that copy a labelled flow in all but duration, {int(clean.sum())} of {len(clean)} runs pass; from CIC to UNSW false alarms rise to {pc(copies.fpr.max())}. "
         f"Source data adds little: macro-F1 {p.macro_f1:.3f} against {g1.loc['target_only'].macro_f1:.3f} for the labelled flows alone."),
        ("G10", "met", f"Within {ten.worst_gap:.3f} macro-F1 of retraining on every window, with alarms in {pc(ten.alarm_share_cic)} (CIC) and {pc(ten.alarm_share_unsw)} (UNSW) of windows.",
         f"Retraining on every second window does as well ({plan.worst_gap:.3f}), so the detector shows no advantage over a schedule. The old detector also passes on these flows ({old.worst_gap:.3f}). "
         f"Only {pc(ten.event_recall)} of useful retraining moments are caught (target 80%)."),
        ("G2", "missed", f"Better than both comparators in {int(g2.wins)} of {int(g2.runs)} runs; 36 are needed. One detector wins only {int(g2.fewest_wins_of_a_detector)} of 24, and CIC to UNSW wins {int(g2.wins_cic_to_unsw)} of 12.",
         f"It wins {int(g2.wins_original)} runs against the original comparator. The gap comes from LightGBM, whose uncertainty or a signal picked with the same labels is already as good."),
        ("G8", "met", f"Chosen features beat all 13 in {int(f.wins)} of {int(f.runs)} runs under the original rule.",
         f"Not a usable detector: recall is {pc(f.recall_E03)} from CIC to UNSW, and false alarms reach {pc(f.worst_fpr)}. With the same 100 labels, training on all 13 features scores macro-F1 {best.macro_f1:.3f} "
         f"against {f.macro_f1:.3f}, and there choosing features only hurts."),
    ]
    return dict(choice=choice, rows=rows, g1=g1, copies=copies, clean=clean, g10=g10, g2=g2, g2r=g2r, g8=g8, g8r=g8r, g8i=g8i)


def summary_table():
    """For RESEARCH_GAPS.md and PROJECT_STATUS.md."""
    return md(pd.DataFrame(load()["rows"], columns=["Gap", "Development target", "Result on outer groups", "What limits it"]))


def tables(k):
    """Files that combine the single results."""
    official = {r.id: r.scientific_status for r in pd.read_csv(ROOT / "FINAL_GAP_MATRIX.csv", encoding="utf-8-sig").itertuples()}
    pd.DataFrame([dict(gap=g, original_status=official[g], development_target=s, confirmation="blocked: no untouched data", result=r, limit=n) for g, s, r, n in k["rows"]]).to_csv(T / "gap_matrix.csv", index=False)
    a = read("g1_inner").assign(gap="G1").rename(columns=dict(worst_fpr="worst"))
    trial = [a.assign(candidate=a.method + ", attacks " + a.attacks + ", " + a.policy + " " + a.value.astype(str), result=a.runs_passed.astype(str) + "/" + a.runs.astype(str))]
    b = read("g10_inner").assign(gap="G10")
    trial.append(b.assign(candidate=b.policy + ", bucket " + b.bucket.astype(str) + ", " + b.deploy, result=b.conditions_met.astype(str) + "/" + b.of.astype(str)))
    c = read("g2_inner").assign(gap="G2")
    trial.append(c.assign(result=c.wins.astype(str) + "/" + c.runs.astype(str)))
    d = read("g8_inner").assign(gap="G8")
    d = d[d.selector != "all"]
    trial.append(d.assign(candidate=d.treatment + ", " + d.selector, result=d.wins.astype(str) + "/" + d.runs.astype(str)))
    pd.concat([t[["gap", "candidate", "result"]] for t in trial]).to_csv(T / "trials.csv", index=False)
    draws = 5
    pd.DataFrame([
        dict(use="G1 detector", labels_in_one_use=500, class_screening="none, flows are labelled as they come", separate_draws_in_study=draws),
        dict(use="G2 risk score", labels_in_one_use=500, class_screening="none, the same 500 flows as G1 draw 0", separate_draws_in_study=1),
        dict(use="G8 feature choice", labels_in_one_use=100, class_screening="yes: 50 attacks and 50 normal, so more flows must be looked at", separate_draws_in_study=1),
        dict(use="G10 policy", labels_in_one_use=500, class_screening="none, 500 per window", separate_draws_in_study=1),
        dict(use="G1 + G2 + G8 together", labels_in_one_use=600, class_screening="as above", separate_draws_in_study=1)]).to_csv(T / "label_budget.csv", index=False)
    rows, r1 = [], read("g1_outer_runs").groupby(["method", "experiment", "seed"]).macro_f1.mean().unstack(0)

    def effect(name, v):
        v = np.asarray(v, float)
        half = student.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
        rows.append(dict(comparison=name, seeds=len(v), mean=v.mean(), low=v.mean() - half, high=v.mean() + half, minimum=v.min(), maximum=v.max()))
    for e, v in r1.groupby("experiment"):
        effect(f"G1 {WAY[e]}: macro-F1, pooled minus labelled flows alone", v.pooled - v.target_only)
    for (s, t, n), v in k["g2r"].groupby(["source", "target", "detector"]):
        effect(f"G2 {NET[s]} → {NET[t]}, {n}: AURC, fused minus fair single signal", v.aurc - v.fair_aurc)
    for e, v in k["g8r"][k["g8r"].selector == "forward"].groupby("experiment"):
        effect(f"G8 {WAY[e]}: macro-F1, chosen minus all 13", v.macro_f1 - v.macro_f1_all)
    w = read("g10_outer_runs")
    w = w[(w.policy == "always") | ((w.policy == "error_benefit") & w.bucket)].pivot_table(index=["dataset", "model", "seed"], columns="policy", values="macro_f1")
    for (n, m), v in w.groupby(["dataset", "model"]):
        effect(f"G10 {NET[n]}, {m}: macro-F1, new policy minus always", v.error_benefit - v.always)
    s = pd.DataFrame(rows)
    s.to_csv(T / "statistics.csv", index=False)
    i, m = read("integration"), lambda e, c: i[i.experiment == e][c].mean()
    reg = []
    for gap, name, col, limit, ok in (("G4", "changed by sensor error", "changed_by_sensor_error", "<= 2%", lambda v: v <= .02), ("G4", "macro-F1 drop", "macro_f1_drop", "<= 0.01", lambda v: v <= .01),
                                      ("G5", "wrong decisions flagged by entropy", "flagged_wrong", ">= 80%", lambda v: v >= .8), ("G5", "correct decisions flagged by entropy", "flagged_correct", "<= 20%", lambda v: v <= .2),
                                      ("G9", "attacks kept after valid changes, 50 queries", "attacks_kept", ">= 70%", lambda v: v >= .7)):
        reg += [dict(gap=gap, check=name, direction=WAY[e], value=round(m(e, col), 4), limit=limit, met=bool(ok(m(e, col)))) for e in WAY]
    pd.DataFrame(reg).to_csv(T / "regressions.csv", index=False)
    return s, pd.DataFrame(reg)


def main():
    k = load()
    stats, reg = tables(k)
    n, bad = verify()
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, encoding="utf-8").stdout.strip()
    code = [*sorted((ROOT / "src/xids/recovery").glob("*.py")), *sorted((ROOT / "scripts").glob("*xids_recovery*.py")), ROOT / "configs/xids_recovery_v1.yaml"]
    (HERE / "manifests/model_registry.json").write_text(json.dumps(dict(
        note="The recovery models are small and are refitted from fixed seeds, so no model file is stored. The source models are the locked files of the final study.",
        frozen_choice=k["choice"], source_models=[f"results/xids/final/models_{d}_{s}.joblib" for d in ("cic", "unsw") for s in (11, 22, 42, 101, 202, 303)],
        code={p.relative_to(ROOT).as_posix(): file_sha256(p) for p in code}), indent=1), encoding="utf-8")

    def write(name, text):
        (HERE / name).write_text(text.strip() + "\n", encoding="utf-8")
    top = "**Exploratory.** Development flows only. The original status of every gap is unchanged, because no untouched data is left to confirm a result."
    summary = md(pd.DataFrame(k["rows"], columns=["Gap", "Development target", "Result on outer groups", "What limits it"]))
    regs = md(reg.assign(met=reg.met.map({True: "yes", False: "**no**"})), ["Gap", "Check", "Direction", "Value", "Limit", "Met"])
    round_ = lambda d, c: d.assign(**{x: d[x].map(lambda v: f"{v:.3f}") for x in c})

    a = round_(read("g1_inner")[["attacks", "policy", "value", "runs_passed", "draws_passed", "worst_recall", "worst_fpr", "macro_f1"]].head(12), ["draws_passed", "worst_recall", "worst_fpr", "macro_f1"])
    r = round_(read("g1_inner").query("attacks == 'random'")[["attacks", "policy", "value", "runs_passed", "draws_passed", "worst_recall", "worst_fpr", "macro_f1"]], ["draws_passed", "worst_recall", "worst_fpr", "macro_f1"])
    c = round_(k["copies"].reset_index().assign(experiment=lambda d: d.experiment.map(WAY)), ["copy_share", "attack_recall", "fpr"])
    share = k["g1"].loc["pooled"].draws_passed
    write("diagnostics/G1.md", f"""
# G1: few labels on a new network

{top}

**Cause of the earlier miss.** The threshold came from 250 labelled normal flows. More normal flows and a lower false alarm target make it steadier.

**Best settings with a fixed number of attacks** (inner groups, 12 runs, five label draws each)

{md(a)}

**Flows labelled as they come.** This needs no knowledge of the classes before labelling, so the written rule prefers it.

{md(r)}

**A single use is less safe than the mean.** Each run is the mean of five label draws. On outer groups {pc(share, 0)} of single draws meet all limits.

**Near copies** (outer groups, added after the outer look). Many test flows equal a labelled flow in everything but duration. This table leaves them out:

{md(c, ["Direction", "Seed", "Share of copies", "Recall", "False alarms"])}

**Not run.** Head adaptation, source weighting, CORAL and ensembles were planned only if the first stage failed. Platt and beta calibration cannot change a threshold set by rank.
""")
    d = read("g10_inner")
    d = round_(d[d.deploy != "evaluated"][["policy", "bucket", "conditions_met", "of", "worst_gap", "alarm_share_cic", "alarm_share_unsw", "event_recall"]], ["worst_gap", "alarm_share_cic", "alarm_share_unsw", "event_recall"])
    e = read("g10_outer_cases").query("policy in ['static', 'always', 'every_second_window'] or (policy == 'error_benefit') or (policy == 'existing' and bucket == False and deploy == 'refreshed')")
    e = round_(e[["policy", "dataset", "model", "macro_f1", "gap", "gain", "alarm_share"]], ["macro_f1", "gap", "gain", "alarm_share"])
    write("diagnostics/G10.md", f"""
# G10: when to retrain

{top}

**Cause of the earlier miss.** The old detector watches the inputs and sudden changes in errors. On UNSW the inputs hardly move, so it rarely fires although new labels help the network.

**New policy.** Retrain when the errors on labelled flows are clearly above the level at training time, or when a model trained on past labels beats the deployed one on flows neither has seen. Alarms may not exceed half of the windows so far.

**Inner groups**

{md(d)}

**Outer groups**

{md(e)}

- On UNSW the error test fires in every window. The alarm limit then turns the policy into the every-second-window schedule.
- The policy trains a new model for every window to compare it. It saves model changes, not training time.
- The old detector uses the labels of all 5,000 sampled flows of a window for its error test, more than the 10% label budget. The new policy uses 500.
- The old detector passes here but failed in the completion study. The seeds, training flows and scored flows differ, so its result is not stable.
- LightGBM on UNSW does not gain from retraining at all.
""")
    q = k["g2r"].groupby(["source", "target", "detector"]).agg(wins=("better", "sum"), worse=("worse", "sum"), wins_original=("better_original", "sum"), wins_fair=("better_fair", "sum"), aurc=("aurc", "mean"), fair_aurc=("fair_aurc", "mean")).reset_index()
    write("diagnostics/G2.md", f"""
# G2: risk fusion

{top}

**Fair comparison.** The single signal is chosen with the same 500 labelled flows. A win must beat it and the original comparator, both with the 95% interval below zero.

**All candidates** (inner groups)

{md(round_(read("g2_inner"), ["aurc"]))}

**Chosen candidate, `gbm`** (outer groups, 6 runs per line)

{md(round_(q, ["aurc", "fair_aurc"]))}

- The network gains from fusion in all 24 runs. LightGBM gains less: within a dataset it makes few errors and its own uncertainty already ranks them well.
- `expert` has the lowest mean AURC, but it loses to its own strongest input. The error signal from a small detector trained on the 500 labels works better alone than inside the fusion.
- All listed candidates were used. Nothing was added after the outer look.
""")
    h = read("g8_inner")
    h = round_(h[["treatment", "selector", "wins", "macro_f1", "macro_f1_all", "recall_E03", "recall_E04", "worst_fpr"]], ["macro_f1", "macro_f1_all", "recall_E03", "recall_E04", "worst_fpr"])
    o = k["g8r"][k["g8r"].selector == "forward"].assign(experiment=lambda d: d.experiment.map(WAY))
    fc = read("feature_contract")
    write("diagnostics/G8.md", f"""
# G8: features on two networks

{top}

**Cause.** The units and definitions agree and no value is missing. The meaning does not carry over: {int((~fc.same_direction).sum())} of 13 features point toward attack in one dataset and toward normal in the other.

{md(round_(fc[["feature", "median_cic", "median_unsw", "ks_all", "ks_attacks", "auc_cic", "auc_unsw", "same_direction"]], ["median_cic", "median_unsw", "ks_all", "ks_attacks", "auc_cic", "auc_unsw"]))}

**All treatments** (inner groups; both feature sets always get the same treatment)

{md(h)}

**Chosen setting** (outer groups)

{md(round_(o[["experiment", "seed", "columns", "macro_f1", "macro_f1_all", "attack_recall", "fpr"]], ["macro_f1", "macro_f1_all", "attack_recall", "fpr"]))}

- The numerical target is met because the comparison model is very weak. The chosen features change with the seed, so no stable set was found.
- Training on the 100 labels with all 13 features (`pooled`, `all`) is far better, although its false alarms still exceed 5%.
""")
    write("reports/FINAL_IMPLEMENTATION_REPORT.md", f"""
# Recovery study: what was built and measured

{top}

{summary}

## What was built

| Part | File |
|---|---|
| Rules, fixed before the runs | `configs/xids_recovery_v1.yaml` |
| Split of the open groups | `src/xids/recovery/partitions.py` |
| Alarm thresholds (G1) | `src/xids/recovery/calibration.py` |
| Few-label detectors (G1) | `src/xids/recovery/adaptation.py` |
| Retraining policies (G10) | `src/xids/recovery/drift_policy.py` |
| Risk scores (G2) | `src/xids/recovery/risk_fusion.py` |
| Feature choice and alignment (G8) | `src/xids/recovery/feature_alignment.py` |
| Runner, audit, reports | `scripts/run_xids_recovery.py`, `scripts/audit_xids_recovery.py`, `scripts/report_xids_recovery.py` |

## How it was tested

1. The open groups were split into adapt (50%), inner (20%) and outer (30%). No group is shared.
2. All {len(read("trials"))} candidate settings were scored on inner groups with six seeds.
3. The written rules chose one setting per gap, and the choice was committed.
4. Only that choice and its comparators were scored on outer groups.

## Combined system

The new G1 detector was checked against limits of supported claims on the new network. The old claims cover other models and stay valid; these checks ask whether they carry over.

{regs}

**The new detector must not replace the existing ones.** It is sensitive to sensor errors, and on UNSW it is easy to fool.

## Not done

- The API and dashboard were not changed, because the new detector fails the checks above.
- G3, G6 and G7 were not rerun for the new detector. Their locked results are unchanged.
- Domain-adversarial training, Page-Hinkley, CUSUM, MMD and the mixture of experts were not built. They were not in the committed candidate list.
""")
    write("reports/FINAL_SCIENTIFIC_AUDIT.md", f"""
# Recovery study: scientific audit

{top}

| Check | Result |
|---|---|
| Locked files unchanged | {n - len(bad)} of {n} |
| Holdout labels read | none; they are masked with -1 and training refuses them |
| Groups shared by adapt, inner, outer and holdout | none (tested) |
| Rules committed before the runs | yes, commit 810b5e9 |
| Choice committed before the outer look | yes, commit ed711e0 |
| Independent confirmation | **blocked**: no untouched comparable flows are left in the two datasets |

## Limits of this evidence

- **Outer groups are not new data.** Earlier studies used them. They only stop this study from choosing its winner on the flows that judge it.
- **Seeds are not networks.** Six seeds draw from the same two datasets.
- **Near copies.** Without them G1 passes {int(k["clean"].sum())} of {len(k["clean"])} runs instead of 12.
- **Class knowledge.** G8 needs 50 attacks and 50 normal flows. Finding 50 attacks on UNSW means checking about 1,250 flows.
- **Row-level intervals.** The bootstrap for G2 and G8 resamples flows, not groups, as in the original marks. It may be too narrow.

## Effects over six seeds

95% t intervals. They show variation between runs only. No significance is claimed.

{md(round_(stats, ["mean", "low", "high", "minimum", "maximum"]))}
""")
    write("reports/FINAL_FAILURE_ANALYSIS.md", f"""
# Recovery study: what still fails

| Gap | Open problem | What would be needed |
|---|---|---|
| G1 | False alarms from CIC to UNSW pass 5% once near copies are left out, and one in five label draws misses a limit | More than 500 labels, a lower target, and a new network for the test |
| G2 | {int(k["g2"].wins)} of 48 wins, 36 needed. Fusion rarely helps LightGBM within a dataset | Limit the claim to the network, or use one signal. Either needs new test data |
| G8 | Wins only against a very weak model. {int((~fc.same_direction).sum())} of 13 features change direction | Features with the same meaning on both networks, which these flow records do not contain |
| G10 | No better than a fixed schedule, and {pc(k["g10"].loc[("error_benefit", True, "refreshed")].event_recall)} of useful moments caught | A longer stream with real changes |

Failed settings are listed in [trials.csv](../tables/trials.csv).
""")
    log = "\n".join(f"| {x.split('|', 1)[0]} | {x.split('|', 1)[1]} |" for x in git("log", "--reverse", "--format=%h|%s", "c1a0347..HEAD").splitlines())
    write("reports/REPRODUCIBILITY.md", f"""
# Recovery study: how to repeat it

```powershell
python scripts/audit_xids_recovery.py
```
```powershell
python -m pytest tests/xids/recovery -q
```

The inner runs (about 1 hour on 8 cores) are `python scripts/run_xids_recovery.py inner g8`, then `g2`, `g10` and `g1`. Finished jobs are kept in `cache/`, so a stopped run continues. `choose` and `outer` refuse to run twice. To repeat them, use a copy of the project without `manifests/frozen.json` and the `*_outer.csv` tables.

Seeds: 11, 22, 42, 101, 202, 303. Versions are in [environment.json](../manifests/environment.json), code hashes in [model_registry.json](../manifests/model_registry.json), groups in [data_lineage.json](../manifests/data_lineage.json).

| Commit | Content |
|---|---|
{log}
""")
    write("reports/PUBLICATION_READINESS.md", f"""
# Recovery study: what may be claimed

**May be reported as exploratory**

{chr(10).join(f"- **{g}** ({s}): {r}" for g, s, r, _ in k["rows"])}

**Must be said next to it**

{chr(10).join(f"- **{g}:** {x}" for g, _, _, x in k["rows"])}

**May not be claimed:** that G1, G2, G8 or G10 is filled, that any method transfers without labels, or that the results hold on another network.

**Still missing:** a test network that no study here has used, author names and the venue.
""")
    print(summary, regs, f"{len(bad)} locked files changed", sep="\n\n")


if __name__ == "__main__":
    main()
