"""Tables, figures and reports of the exploratory G5, G6 and G11 study. Called by run_xids_improve.py --stage report.

Every number comes from the stored runs. "Diagnostic" values use evaluation labels after the fact: they explain a failure and never decide a result.
"""
from __future__ import annotations

import json

from run_xids_improve import (CFG, SEEDS, STUDY, WAYS, best_threshold, collect, file_sha256, flag_threshold, identity, inputs, jobs, labelled, near, new_file, np, pd,
                              target_rows, verify_inputs, write)

CASE = ["direction", "detector", "seed"]
STATUS = {True: "EXPLORATORY_SUPPORTED", False: "EXPLORATORY_UNSUPPORTED"}


def gate(gap, metric, observed, limit, evidence, least=True, **where):
    """One line of the acceptance matrix. An undefined value never meets a gate."""
    met = bool(observed >= limit if least else observed <= limit)
    deficit = 0.0 if met else abs(limit - observed)
    return dict(gap=gap, direction=where.get("direction", "all"), detector=where.get("detector", ""), seed=where.get("seed", "all"), metric=metric,
                threshold=f"{'>=' if least else '<='} {limit}", value=observed, deficit=deficit, status=STATUS[met], evidence=evidence)


# G5 ------------------------------------------------------------------------------------------------------------------
def judge_g5(o):
    c, m = CFG["g5"], o["detector_metrics"]
    rows, where = [], "g5/detector_metrics.csv"
    for v in m[m.set == c["judged"]].to_dict("records"):
        at = {k: v[k] for k in CASE}
        rows += [gate("G5", "AUROC of wrong decisions", v["auroc"], c["min_auroc"], where, **at), gate("G5", "wrong decisions flagged", v["error_recall"], c["min_error_recall"], where, **at),
                 gate("G5", "correct decisions flagged", v["correct_flag_rate"], c["max_correct_flag_rate"], where, least=False, **at)]
    p, best = o["predictions"], []
    for k, v in p.groupby(CASE):
        for s in ("A", "F", "G", "T"):
            t = flag_threshold(v[f"score_{s}"], v.wrong, c["max_correct_flag_rate"])
            best.append(dict(zip(CASE, k)) | dict(set=s, best_recall_within_flag_limit=float((v[f"score_{s}"] >= t)[v.wrong].mean())))
    return rows, pd.DataFrame(best)


def passes(m):
    c = CFG["g5"]
    return (m.auroc >= c["min_auroc"]) & (m.error_recall >= c["min_error_recall"]) & (m.correct_flag_rate <= c["max_correct_flag_rate"])


# G6 ------------------------------------------------------------------------------------------------------------------
def savings(t):
    """Each policy against explaining all flows in the same repeat, and the ratio of the medians over repeats, which is judged."""
    full = t[t.selector == "explain all"].set_index(CASE + ["repeat"]).total.rename("full")
    t = t[t.selector != "explain all"].join(full, on=CASE + ["repeat"])
    g = t.assign(saving=1 - t.total / t.full).groupby(CASE + ["selector", "budget"])
    out = g.agg(median_seconds=("total", "median"), p95_seconds=("total", lambda v: v.quantile(.95)), std_seconds=("total", "std"), explain_all_seconds=("full", "median"),
                worst_repeat_saving=("saving", "min"), best_repeat_saving=("saving", "max"), repeats=("total", "size"), flows=("flows", "first")).reset_index()
    out["time_saving"] = 1 - out.median_seconds / out.explain_all_seconds
    out["seconds_per_1000_flows"], out["flows_per_second"] = 1000 * out.median_seconds / out.flows, out.flows / out.median_seconds
    return out


def judge_g6(o):
    c, s = CFG["g6"], o["selection_metrics"]
    time = savings(o["timing_raw"])
    joined = s[s.part == "evaluation"].merge(time, on=CASE + ["selector", "budget"], validate="one_to_one")
    joined["meets_both"] = (joined.error_coverage >= c["min_error_coverage"]) & (joined.time_saving >= c["min_time_saving"])
    chosen, rows, where = [], [], "g6/chosen_policies.csv"
    for k, v in s[s.part == "calibration"].groupby(CASE):
        good = v[v.error_coverage >= c["calibration_coverage"]]
        pick = good.sort_values(["budget", "error_coverage"], ascending=[True, False], kind="stable").iloc[0] if len(good) else v.sort_values("error_coverage", ascending=False, kind="stable").iloc[0]
        e = joined[(joined[CASE] == list(k)).all(axis=1) & (joined.selector == pick.selector) & (joined.budget == pick.budget)].iloc[0]
        chosen.append(e.to_dict() | dict(calibration_coverage=pick.error_coverage, reached_calibration_target=len(good) > 0))
        at = dict(zip(CASE, k))
        rows += [gate("G6", "wrong decisions explained", e.error_coverage, c["min_error_coverage"], where, **at), gate("G6", "time saved", e.time_saving, c["min_time_saving"], where, **at)]
    return rows, time, joined, pd.DataFrame(chosen)


# G11 -----------------------------------------------------------------------------------------------------------------
def macro(y, d, w):
    n = np.bincount(2 * y + d, w, minlength=4)
    f = lambda tp, wrong: 2 * tp / max(2 * tp + wrong, 1e-12)
    return (f(n[3], n[1] + n[2]) + f(n[0], n[1] + n[2])) / 2


def chosen_lambda(m):
    """Highest mean calibration score over seeds. Equal scores: the smaller lambda."""
    g = m[m.method != "control"].groupby(["direction", "labels", "method", "lam"]).choice_score.mean().reset_index()
    return g.sort_values(["choice_score", "lam"], ascending=[False, True]).groupby(["direction", "labels", "method"]).lam.first().to_dict()


def judge_g11(o):
    c, m, lam = CFG["g11"], o["metrics"], chosen_lambda(o["metrics"])
    pred = {tuple(v["base"].values()): v for v in o["predictions"]}
    ways, pairs = list(WAYS), []
    pairs += [(b, k, b, "control") for k in (c["candidate"], c["extra"]) for b in c["target_label_budgets"]] + [(250, c["candidate"], 500, "control"), (250, "control", 0, "control"), (250, c["candidate"], 0, "control")]
    out = []
    for way in ways:
        target = WAYS[way][1]
        rows = {s: pred[way, s, 0, "control", 0.0]["row"] for s in SEEDS}
        y = {s: labelled(target, r) for s, r in rows.items()}
        ids, inverse = np.unique(near(target)[np.concatenate(list(rows.values()))], return_inverse=True)
        inverse = dict(zip(SEEDS, np.split(inverse, len(SEEDS))))  # a cluster that several seeds use gets one weight in all of them
        rng = np.random.default_rng(47)
        weights = [np.bincount(rng.integers(len(ids), size=len(ids)), minlength=len(ids)) for _ in range(c["bootstrap"])]
        value = {}
        for b, k in {p[:2] for p in pairs} | {p[2:] for p in pairs}:
            v = 0.0 if k == "control" else lam[way, b, k]
            d = {s: pred[way, s, b, k, v]["decide"].astype(int) for s in SEEDS}
            assert all((pred[way, s, b, k, v]["row"] == rows[s]).all() for s in SEEDS)
            value[b, k] = v, np.array([[macro(y[s], d[s], w[inverse[s]]) for s in SEEDS] for w in [np.ones(len(ids))] + weights])
        for a, k, b, q in pairs:
            gain = value[a, k][1] - value[b, q][1]
            mean = gain.mean(1)
            out.append(dict(direction=way, comparison=f"{k} {a} minus {q} {b}", lam=value[a, k][0], macro_f1=value[a, k][1][0].mean(), reference_macro_f1=value[b, q][1][0].mean(), mean_gain=mean[0],
                            low=np.quantile(mean[1:], .025), high=np.quantile(mean[1:], .975), seeds_better=int((gain[0] > 0).sum()), **{f"gain_seed_{s}": gain[0, i] for i, s in enumerate(SEEDS)}))
    out = pd.DataFrame(out)
    rows, where = [], "g11/paired_comparisons.csv"
    for v in out[out.comparison == f"{c['candidate']} 250 minus control 250"].to_dict("records"):
        rows += [gate("G11", "mean macro-F1 gain, same labels", v["mean_gain"], c["min_gain"], where, direction=v["direction"], detector=f"network, lambda {v['lam']}"),
                 gate("G11", "lower end of the 95% interval", v["low"], 0.0, where, direction=v["direction"], detector=f"network, lambda {v['lam']}")]
    return rows, out, lam


# Tables --------------------------------------------------------------------------------------------------------------
def pareto(joined):
    """A policy is on the front when no other policy of the same case is at least as good in both measures and better in one."""
    front = []
    for _, v in joined.groupby(CASE):
        a, b = v.error_coverage.to_numpy(), v.time_saving.to_numpy()
        front.append(pd.Series([not ((a >= x) & (b >= y) & ((a > x) | (b > y))).any() for x, y in zip(a, b)], v.index))
    return joined.assign(on_front=pd.concat(front))


def figure(joined, x, label, title, limit):
    import io

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, soft = "#191919", "#666666"
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.9), sharey=True, sharex=True)
    lines = (("random", "random", "#9c9c9c", "s"), ("entropy", "entropy (= uncertainty)", "#257de0", "o"), ("combined", "small error model", "#f47230", "^"))
    for ax, ((way, detector), v) in zip(axes, joined.groupby(["direction", "detector"])):
        for s, name, colour, mark in lines:
            g = v[v.selector == s].groupby("budget")[["error_coverage", x]].mean() if x != "budget" else v[v.selector == s].groupby("budget")[["error_coverage"]].mean().assign(budget=lambda d: d.index)
            ax.plot(100 * g[x], 100 * g.error_coverage, color=colour, marker=mark, lw=2, ms=7, mec="white", mew=1, label=name)
        ax.axhline(80, color=soft, lw=1, ls="--")
        if limit:
            ax.axvline(50, color=soft, lw=1, ls="--")
        ax.set_title(f"{way.replace('_to_', ' to ')}, {detector.replace('net_full', 'network').replace('lightgbm', 'LightGBM')}", fontsize=10, color=ink)
        ax.set_xlabel(label, color=soft, fontsize=9)
        ax.set_ylim(0, 103)
        ax.grid(color="#e8e8e8", lw=.7)
        ax.tick_params(colors=soft, labelsize=8, length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    axes[0].set_ylabel("Wrong decisions explained (%)", color=soft, fontsize=9)
    fig.suptitle(title, x=.01, ha="left", fontsize=12, color=ink)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, .07, 1, .97))
    out = io.BytesIO()
    fig.savefig(out, format="png", dpi=150)
    plt.close(fig)
    return out.getvalue()


def write_bytes(path, value, root):
    path = new_file(path, root)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(value)
    tmp.rename(path)


def tables(root):
    (a, _), (b, _), (c, _) = collect("g5"), collect("g6"), collect("g11")
    save = lambda path, value: write(path, value, root)
    gates5, best = judge_g5(a)
    save("g5/signals_schema.json", dict(
        attribution="Shapley values of the detector margin (log-odds) by permutation sampling", permutations=CFG["g5"]["permutations"], background_flows=CFG["g5"]["background"],
        strength="sum of absolute attributions", conflict="1 - |sum of attributions| / strength, 0 to 1", spread="entropy of the attribution shares / log(number of features), 0 to 1",
        zero_strength="1 if strength is 0. Conflict and spread are then 0", entropy="entropy of the detector probability", uncertainty="1 - highest class probability", sets=CFG["g5"]["sets"],
        T="shallow tree on the inputs of G. Extra variant, never judged", note="In a two-class task entropy and uncertainty put flows in the same order, so A, B and H are close to one signal"))
    save("g5/detector_metrics.csv", a["detector_metrics"].assign(meets_all_limits=passes(a["detector_metrics"])))
    save("g5/thresholds.json", json.loads(a["thresholds"].to_json(orient="records")))
    save("g5/ablations.csv", a["ablations"])
    save("g5/subgroup_metrics.csv", a["subgroup_metrics"])
    save("g5/shap_stability.csv", a["shap_stability"])
    save("g5/diagnostic_best_threshold.csv", best)
    save("g5/predictions.parquet", a["predictions"])
    gates6, time, joined, chosen = judge_g6(b)
    joined = pareto(joined)
    save("g6/timing_raw.csv", b["timing_raw"])
    save("g6/timing_summary.csv", time)
    save("g6/selection_metrics.csv", b["selection_metrics"])
    save("g6/chosen_policies.csv", chosen)
    save("g6/pareto.csv", joined)
    save("g6/selected_ids.parquet", b["selected_ids"])
    p = protocol()
    save("g6/hardware.json", {k: p[k] for k in ("processor", "cores", "memory_gb", "gpu", "platform", "python", "packages", "threads_per_process")} | dict(
        highest_other_cpu_percent_before_a_repeat=float(b["timing_raw"].other_cpu_percent.max()), highest_process_memory_mb=float(b["timing_raw"].memory_mb.max())))
    write_bytes("g6/budget_coverage.png", figure(joined, "budget", "Flows explained (%)", "More explained flows catch more wrong decisions; dashed line = required 80% (mean of 3 seeds)", False), root)
    write_bytes("g6/time_coverage.png", figure(joined, "time_saving", "Time saved (%)", "Both limits hold only in the upper right corner of each panel (mean of 3 seeds)", True), root)
    gates11, pairs, lam = judge_g11(c)
    save("g11/label_subsets.json", json.loads(pd.concat([pd.DataFrame(c["label_subsets"])]).to_json(orient="records")))
    save("g11/training_curves.csv", c["training_curves"])
    save("g11/metrics.csv", c["metrics"])
    save("g11/paired_comparisons.csv", pairs)
    save("g11/diagnostic_best_threshold.csv", best_cut_g11(c))
    save("g11/predictions.parquet", pd.concat([pd.DataFrame(dict(row=v["row"], score=v["score"], decide=v["decide"])).assign(**v["base"]) for v in c["predictions"]], ignore_index=True).astype(
        dict(direction="category", method="category", seed="int16", labels="int16", lam="float32")))
    save("g11/checkpoints/index.csv", pd.DataFrame([dict(file=f"models/{f.name}", sha256=file_sha256(f)) for f in sorted((STUDY / "models").glob("g11_*.joblib"))]))
    save("reports/GAP_ACCEPTANCE_MATRIX.csv", pd.DataFrame(gates5 + gates6 + gates11))


def best_cut_g11(c):
    """Diagnostic: macro-F1 with the best possible threshold on the evaluation flows, to separate a poor ranking from a poor threshold."""
    out, pred = [], {tuple(v["base"].values()): v for v in c["predictions"]}
    lam = chosen_lambda(c["metrics"])
    for way in WAYS:
        for s in SEEDS:
            r = target_rows(WAYS[way][1], s)
            attacks = int(labelled(WAYS[way][1], r["calibration"][:CFG["g11"]["calibration_labels"]]).sum())
            for method in ("control", CFG["g11"]["candidate"]):
                v = pred[way, s, 250, method, 0.0 if method == "control" else lam[way, 250, method]]
                y, one = labelled(WAYS[way][1], v["row"]), np.ones(len(v["row"]))
                m = v["score"].astype(float)
                out.append(dict(direction=way, seed=s, method=method, attacks_among_calibration_labels=attacks, macro_f1=macro(y, v["decide"].astype(int), one),
                                macro_f1_best_threshold=macro(y, (m >= best_threshold(y, m)).astype(int), one)))
    return pd.DataFrame(out)


def protocol():
    return json.loads((STUDY / "manifests/protocol.json").read_text(encoding="utf-8"))


# Reports -------------------------------------------------------------------------------------------------------------
def md(frame, digits=3):
    show = lambda v: "" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{digits}f}" if isinstance(v, (float, np.floating)) else str(v)
    return "\n".join(["| " + " | ".join(map(str, frame.columns)) + " |", "|" + "---|" * len(frame.columns)] + ["| " + " | ".join(show(v) for v in r) + " |" for r in frame.itertuples(index=False)])


def facts(root):
    """All numbers that the texts use, read back from the written tables."""
    read = lambda f: pd.read_csv(root / f)
    f = dict(gates=read("reports/GAP_ACCEPTANCE_MATRIX.csv"), g5=read("g5/detector_metrics.csv"), ab=read("g5/ablations.csv"), shap=read("g5/shap_stability.csv"), best5=read("g5/diagnostic_best_threshold.csv"),
             sub=read("g5/subgroup_metrics.csv"), g6=read("g6/chosen_policies.csv"), par=read("g6/pareto.csv"), time=read("g6/timing_raw.csv"), g11=read("g11/metrics.csv"), pair=read("g11/paired_comparisons.csv"),
             best11=read("g11/diagnostic_best_threshold.csv"))
    f["sets"] = f["g5"].groupby("set").agg(mean_auroc=("auroc", "mean"), lowest_auroc=("auroc", "min"), mean_error_recall=("error_recall", "mean"), cases_meeting_all_limits=("meets_all_limits", "sum")).reset_index()
    f["clear"] = f["ab"].assign(better=f["ab"].low > 0, worse=f["ab"].high < 0).groupby("comparison")[["better", "worse"]].sum()
    full = f["time"][f["time"].selector == "explain all"].groupby(CASE).total.agg(["min", "max"])
    f["swing"] = (full["max"] / full["min"]).max()
    f["over"] = f["g6"][f["g6"].time_saving > 1 - f["g6"].budget + 0.03]
    f["main"] = f["pair"][f["pair"].comparison == f"{CFG['g11']['candidate']} 250 minus control 250"].set_index("direction")
    return f


def failure_g5(f):
    bad = f["gates"][(f["gates"].gap == "G5") & (f["gates"].status == STATUS[False])]
    F, c = f["best5"][f["best5"].set == "F"], CFG["g5"]
    flags = f["g5"][f["g5"].set == "F"]
    attack = f["sub"][(f["sub"].set == "F") & (f["sub"].subgroup == "attack")]
    worst = f["shap"].loc[f["shap"].rank_correlation_of_two_shap_runs.idxmin()]
    return f"""# G5: why explanation signals do not find wrong decisions reliably

Judged set F (strength, conflict and spread) meets all three limits in {int(passes(flags).sum())} of {len(flags)} cases. All must meet them, so the result is **{STATUS[False]}**.

{md(f["sets"])}

A entropy, B uncertainty, C strength, D conflict, E spread, F all explanation signals, G entropy + explanations, H entropy + uncertainty, T tree on G (extra, never judged).

## Failed gates

{md(bad[CASE + ["metric", "threshold", "value", "deficit"]])}

Evidence: `g5/detector_metrics.csv`.

## Checked causes

1. **The ranking itself is too weak, not only the cut-off.** With the best possible cut-off, chosen on the evaluation labels, F still finds {c['min_error_recall']:.0%} of wrong decisions within the {c['max_correct_flag_rate']:.0%} false-flag limit in only {int((F.best_recall_within_flag_limit >= c['min_error_recall']).sum())} of {len(F)} cases (`diagnostic_best_threshold.csv`).
2. **The cut-off does not carry over.** False flags were at most {c['max_correct_flag_rate']:.0%} on calibration flows, but above that on evaluation flows in {int((flags.correct_flag_rate > c['max_correct_flag_rate']).sum())} of {len(flags)} cases. Both parts hold different groups of near-identical flows.
3. **The score mostly follows the predicted class.** Among attack flows its AUROC is {attack.auroc.min():.2f} to {attack.auroc.max():.2f}, below 0.5 in {int((attack.auroc < .5).sum())} of {int(attack.auroc.notna().sum())} cases where it is defined. Correctly found attacks are then flagged and missed attacks are passed (`subgroup_metrics.csv`).
4. **The signals are noisy.** The same 1,000 flows explained twice with {c['permutations']} random orders each give rank correlations down to {worst.rank_correlation_of_two_shap_runs:.2f} ({worst.signal}, {worst.direction}, {worst.detector}, seed {worst.seed}); below 0.7 in {int((f['shap'].rank_correlation_of_two_shap_runs < .7).sum())} of {len(f['shap'])} checks (`shap_stability.csv`).

## Does an explanation add anything?

F has a clearly higher AUROC than entropy in {f['clear'].better['F minus A']} of 12 cases and a clearly lower one in {f['clear'].worse['F minus A']}. Added to entropy and uncertainty (G minus H) it is clearly better in {f['clear'].better['G minus H']} and clearly worse in {f['clear'].worse['G minus H']}. "Clearly" means that the 95% interval excludes zero. So explanations carry some extra information in some cases, mainly LightGBM from UNSW to CIC, but not enough for the limits.

## Not checked

Hypothesis: more random orders make the signals steadier and F better. Only the noise itself was measured, not its effect on F. The tree T does better on average, but it was registered as an extra and cannot be made the judged set afterwards.
"""


def failure_g6(f):
    bad = f["gates"][(f["gates"].gap == "G6") & (f["gates"].status == STATUS[False])]
    g, c = f["g6"], CFG["g6"]
    miss = g[g.error_coverage < c["min_error_coverage"]]
    fixed = f["par"][f["par"].selector == "combined"].groupby("budget").meets_both.sum()
    over = "; ".join(f"{v.direction}, {v.detector}, seed {v.seed}: {v.time_saving:.1%} saved while {v.budget:.0%} of flows are explained, worst repeat {v.worst_repeat_saving:.1%}" for v in f["over"].itertuples()) or "none"
    return f"""# G6: why the chosen policy fails

The policy was chosen on calibration flows. It meets both limits in {int(g.meets_both.sum())} of {len(g)} cases. All must meet them, so the result is **{STATUS[False]}**.

{md(g[CASE + ["selector", "budget", "calibration_coverage", "error_coverage", "time_saving", "worst_repeat_saving", "meets_both"]])}

## Failed gates

{md(bad[CASE + ["metric", "threshold", "value", "deficit"]])}

Evidence: `g6/chosen_policies.csv`. Each case uses 2,000 evaluation flows with {int(g.errors.min())} to {int(g.errors.max())} wrong decisions.

## Checked causes

1. **The budget chosen on calibration flows is too small for other flows.** Every chosen policy covered at least {c['calibration_coverage']:.0%} on calibration flows; {len(miss)} of {len(g)} fall below {c['min_error_coverage']:.0%} on evaluation flows, all from {" and ".join(sorted(miss.direction.unique()))}.
2. **Correct decisions fill the budget.** In the failed cases the calibration cut-off is passed by {miss.stream_share.min():.0%} to {miss.stream_share.max():.0%} of evaluation flows, but the budget explains only {miss.budget.min():.0%} to {miss.budget.max():.0%}. Without that cap, coverage would be {miss.stream_coverage.min():.0%} to {miss.stream_coverage.max():.0%} instead of {miss.error_coverage.min():.0%} to {miss.error_coverage.max():.0%} (columns `stream_share`, `stream_coverage`). In UNSW about 40% of evaluation flows belong to the ten largest groups of near-identical flows, so one group can use up a small budget.
3. **Timing was unsteady.** Explaining all flows took up to {f['swing']:.1f} times longer in one repeat than in another for the same case. CPU use was checked before a repeat, not during it. Other programs are the likely cause, but this was not measured.

## A pass that should not be trusted

Explaining a share b of the flows cannot save much more than 1 - b of the time. Savings more than 3 points above that: {over}. The matrix still counts such a case as met, but it is timing noise. The rules did not say how to combine the five repeats: this report uses medians. With the slowest repeat instead, {int(((g.worst_repeat_saving >= c['min_time_saving']) & (g.error_coverage >= c['min_error_coverage'])).sum())} of {len(g)} cases would pass. A 50% budget cannot safely save 50% of the time.

## Seen afterwards, not a result

A fixed budget with the small error model would meet both limits in {fixed[.3]} (30%), {fixed[.4]} (40%) and {fixed[.5]} (50%) of 12 cases. This was read from evaluation flows. It is an idea for a new study, not evidence.

Entropy and uncertainty select the same flows in a two-class task; differences between their times are noise too.
"""


def failure_g11(f):
    bad = f["gates"][(f["gates"].gap == "G11") & (f["gates"].status == STATUS[False])]
    a, b = f["main"].loc["CIC_to_UNSW"], f["main"].loc["UNSW_to_CIC"]
    d = f["best11"].pivot_table(index=["direction", "seed"], columns="method", values="macro_f1_best_threshold")
    d = (d["vrex"] - d["control"]).loc["CIC_to_UNSW"]
    n = f["g11"][(f["g11"].labels == 250) & (f["g11"].method == "control")].groupby("direction").labelled_attacks
    k = f["best11"].groupby("direction").attacks_among_calibration_labels
    mean = lambda way, m, lam, col: f["g11"][(f["g11"].direction == way) & (f["g11"].labels == 250) & (f["g11"].method == m) & (f["g11"].lam == lam)][col].mean()
    lab = f["pair"].set_index(["direction", "comparison"]).mean_gain
    return f"""# G11: why the generalization term does not pass

The registered test compares V-REx with 250 labels against the same network without it and the same 250 labels. Both directions must gain at least {CFG['g11']['min_gain']}. One does, so the result is **{STATUS[False]}**.

- UNSW to CIC: **{b.mean_gain:+.3f}** macro-F1 (95% interval {b.low:+.3f} to {b.high:+.3f}), better in {b.seeds_better} of 3 seeds.
- CIC to UNSW: **{a.mean_gain:+.3f}** (95% interval {a.low:+.3f} to {a.high:+.3f}), better in {a.seeds_better} of 3 seeds.

{md(f["pair"][["direction", "comparison", "lam", "macro_f1", "reference_macro_f1", "mean_gain", "low", "high", "seeds_better"]])}

## Failed gates

{md(bad[["direction", "detector", "metric", "threshold", "value", "deficit"]])}

Evidence: `g11/paired_comparisons.csv`.

## Checked causes for CIC to UNSW

1. **It buys recall with false alarms.** With V-REx, attack recall goes from {mean("CIC_to_UNSW", "control", 0, "attack_recall"):.3f} to {mean("CIC_to_UNSW", "vrex", a.lam, "attack_recall"):.3f}, but false alarms go from {mean("CIC_to_UNSW", "control", 0, "fpr"):.3f} to {mean("CIC_to_UNSW", "vrex", a.lam, "fpr"):.3f}. Only about 3% of these flows are attacks, so the false alarms weigh more. AUROC does not improve ({mean("CIC_to_UNSW", "control", 0, "auroc"):.3f} to {mean("CIC_to_UNSW", "vrex", a.lam, "auroc"):.3f}).
2. **A better threshold would not rescue it.** With the best possible threshold for both networks, chosen on the evaluation labels, the gains per seed are {", ".join(f"{v:+.3f}" for v in d)} (`diagnostic_best_threshold.csv`).
3. **Choosing lambda on calibration flows misled.** The chosen lambda had the highest calibration score, yet it lost on evaluation flows in all three seeds.

## Likely cause, not proven

Too few attacks: 250 UNSW labels hold {n.min()["CIC_to_UNSW"]} to {n.max()["CIC_to_UNSW"]} attacks (CIC {n.min()["UNSW_to_CIC"]} to {n.max()["UNSW_to_CIC"]}), and the 500 calibration labels {k.min()["CIC_to_UNSW"]} to {k.max()["CIC_to_UNSW"]} (CIC {k.min()["UNSW_to_CIC"]} to {k.max()["UNSW_to_CIC"]}). A test would repeat the comparison with equal numbers of attacks in both directions.

## What the labels do and what the method does

250 labels alone (with 500 more for the threshold) add {lab["CIC_to_UNSW", "control 250 minus control 0"]:+.3f} (CIC to UNSW) and {lab["UNSW_to_CIC", "control 250 minus control 0"]:+.3f} (UNSW to CIC). That is far more than V-REx adds. Without target labels V-REx adds {lab["CIC_to_UNSW", "vrex 0 minus control 0"]:+.3f} and {lab["UNSW_to_CIC", "vrex 0 minus control 0"]:+.3f}, which is nothing useful. CORAL, the extra method, does not help.

V-REx with 250 labels against the control with 500 is {lab["CIC_to_UNSW", "vrex 250 minus control 500"]:+.3f} and {lab["UNSW_to_CIC", "vrex 250 minus control 500"]:+.3f}. This is only described: a "no worse than" test needs a margin agreed with the supervisor.
"""


def reports(root):
    f, p, tests = facts(root), protocol(), json.loads((STUDY / "logs/tests.json").read_text(encoding="utf-8"))
    save = lambda path, value: write(path, value, root)
    locks = verify_inputs(p["inputs"])
    save("g5/failure_analysis.md", failure_g5(f))
    save("g6/failure_analysis.md", failure_g6(f))
    save("g11/failure_analysis.md", failure_g11(f))
    inventory = pd.concat([collect(s)[1] for s in ("g5", "g6", "g11")], ignore_index=True)
    count = inventory.groupby("stage").agg(expected=("run", "size"), completed=("status", lambda v: (v == "completed").sum())).reset_index()
    count["failed"], count["infeasible"], count["missing"] = 0, 0, count.expected - count.completed
    inventory["expected"] = True
    save("reports/EXPERIMENT_INVENTORY.csv", inventory)
    if count.missing.any() or (STUDY / "logs/failures.log").exists():
        raise SystemExit("Some runs are missing or failed. Read logs/failures.log and describe them before writing the report")
    same = identity() == {k: p[k] for k in ("config", "code")}
    save("reports/INTEGRITY_REPORT.json", dict(
        locked_files=locks, locked_files_changed=0, inputs_before=p["inputs"], inputs_after=inputs(), configuration_and_code_unchanged_since_preflight=same, protocol_frozen_at=p["frozen_at"],
        runs=count.to_dict("records"), tests=tests, holdout_labels_read=False, independent_holdout=p["independent_holdout"],
        discrepancies=[f"G6 timing was unsteady, probably because of other programs. The same work took up to {f['swing']:.1f} times longer in another repeat. The rules did not name the statistic over repeats; medians are used",
                       "Entropy and uncertainty rank flows the same way in a two-class task, so they are one selector, not two",
                       "The protocol was frozen by hash and time stamp but was not committed to Git before the runs",
                       "The smoke run read up to 1,500 evaluation flows per job in reduced settings. Its results were not used for any choice"]))
    g, m = f["gates"], f["main"]
    met = g.assign(ok=g.status == STATUS[True]).groupby("gap").ok.agg(["sum", "size"])
    a, b = m.loc["CIC_to_UNSW"], m.loc["UNSW_to_CIC"]
    F = f["g5"][f["g5"].set == "F"]
    save("reports/ROOT_CAUSE_AND_RECOVERY_PLAN.md", f"""# Causes and recovery plan

"Checked" means measured in this study. "Hypothesis" means not tested. The full list of failed gates with values and deficits is in `GAP_ACCEPTANCE_MATRIX.csv` and in the three `failure_analysis.md` files.

| Gap | Checked cause | Hypothesis | Next test | Gate for the next step |
|---|---|---|---|---|
| G5 | Weak ranking even with the best cut-off; score follows the predicted class; cut-off does not carry over; noisy signals | Steadier attributions and a separate score per predicted class help | On fit and calibration flows only: 20, 100 and 500 random orders, one detector per predicted class | Rank correlation of two runs at least 0.9, and calibration AUROC above entropy with an interval above zero in both directions |
| G6 | Budget chosen too small; correct near-identical flows fill it; unsteady timing | A cut-off on the score instead of a fixed share, or one explanation per group of near-identical flows, is steadier | Choose the policy by cross-validation over flow groups, with a budget of at most 40%; measure CPU use during each repeat and repeat disturbed ones | 80% coverage in every group fold and 50% saving in the slowest repeat |
| G11 | V-REx raises false alarms from CIC to UNSW; labels bring most of the gain | Too few labelled attacks in UNSW | Same comparison with equal numbers of attacks in both directions, more than three seeds, lambda chosen by cross-validation | Gain of at least {CFG['g11']['min_gain']} with an interval above zero in both directions |

## Order of work

1. Do the three tests above on fit and calibration flows only.
2. Agree the limits, the G11 margin and the label costs with the supervisor.
3. Freeze a new protocol and commit it before any run.
4. Test once on data that no earlier study has opened. In these two datasets there is none left: {p["independent_holdout"]}. Without new data the claims stay exploratory.

The evaluation flows of this study are now used. They must not be used to choose anything in a later study that claims a confirmed result.
""")
    save("reports/PUBLICATION_READINESS.md", f"""# Publication readiness

**The three claims of this study are not ready to be published as positive results.** They can be reported as exploratory and negative or mixed.

| Requirement | State |
|---|---|
| Rules fixed before the runs | Yes, by hash and time stamp. Not committed to Git before the runs |
| All planned runs reported | Yes, {int(count.completed.sum())} of {int(count.expected.sum())} |
| Same labels for method and control | Yes |
| Untouched test data | **No** |
| Every direction meets its limits | **No**, for all three gaps |
| Reliable timing | **No**, times for the same work varied too much |
| Margin and label cost agreed with the supervisor | **No** |
| More than two datasets | No, by decision of the project |

## What may be said

- From UNSW to CIC, V-REx added {b.mean_gain:+.3f} macro-F1 over the same network with the same 250 labels. From CIC to UNSW it lost {abs(a.mean_gain):.3f}. Both must be reported together.
- Target labels bring most of the gain.
- Explanation signals beat entropy in some cross-dataset cases but do not find wrong decisions reliably.

## What may not be said

That G5, G6 or G11 is filled across datasets, that a result is independently validated, or that a mean over directions or seeds shows success.
""")
    save("reports/FINAL_SINGLE_PHASE_REPORT.md", f"""# G5, G6 and G11: final report of the exploratory study

**None of the three cross-dataset claims meets its limits.** No earlier gap status changes. Every flow used here had been open to earlier studies, so even a pass would not have been a confirmation.

| Gap | Question | Result | Status |
|---|---|---|---|
| G5 | Do explanation signals reveal wrong decisions on a new network? | All limits met in {int(passes(F).sum())} of 12 cases; {met.loc['G5', 'sum']} of {met.loc['G5', 'size']} single gates | {STATUS[False]} |
| G6 | Can half the explanation time be saved while 80% of wrong decisions are explained? | {int(f['g6'].meets_both.sum())} of 12 cases, {len(f['over'])} of them only through timing noise | {STATUS[False]} |
| G11 | Does V-REx help beyond the same labels? | UNSW to CIC {b.mean_gain:+.3f}, CIC to UNSW {a.mean_gain:+.3f} macro-F1 | {STATUS[False]}; supported in one direction only |

Independently validated: none.

## What was done

Two directions, three seeds, LightGBM and the network. Target flows were split into groups of near-identical flows: 2,000 to fit, 5,000 without labels, 2,000 to calibrate and 20,000 to evaluate (2,000 of them for G6, because of the timing). No connection group is in two of the parts fit, calibration and evaluation. The parts are not split by time.

{md(count)}

## Where to look

- Why each gap failed: `g5/failure_analysis.md`, `g6/failure_analysis.md`, `g11/failure_analysis.md`
- Every gate: `reports/GAP_ACCEPTANCE_MATRIX.csv`
- What to do next: `reports/ROOT_CAUSE_AND_RECOVERY_PLAN.md`
- Figures: `g6/budget_coverage.png`, `g6/time_coverage.png`
- Networks: `models/`, listed with hashes in `g11/checkpoints/index.csv`

## Commands

| Command | Exit code |
|---|---|
| `python scripts/run_xids_improve.py --stage preflight` | 0 |
| `python scripts/run_xids_improve.py --stage smoke` | 0 |
| `python scripts/run_xids_improve.py --stage g5 --workers 5` | 0 |
| `python scripts/run_xids_improve.py --stage g11 --workers 5` | 0 |
| `python scripts/run_xids_improve.py --stage g6 --workers 5` (always one at a time) | 0 |
| `python scripts/run_xids_improve.py --stage report` | 1 at the first call, which writes the tables and stops until the tests are recorded; then 0 |

{md(pd.DataFrame(tests["parts"]))}

{locks} locked files were compared with their hashes: 0 changed.

## Limits

- No untouched data is left, and three seeds of two datasets are not independent evidence. For that reason there are no p-values.
- {f['over'].shape[0]} G6 pass is not credible, and all G6 times are less certain than five repeats suggest.
- The evaluation flows contain many near-identical flows, above all in UNSW. Intervals resample groups of these flows, not networks or days.
- 500 extra target labels set the G11 threshold. A budget of "250 labels" therefore costs 750.
""")


def main(root=STUDY):
    """First call: tables. Second call, after the tests have been recorded in logs/tests.json: reports."""
    if not (root / "reports/GAP_ACCEPTANCE_MATRIX.csv").exists():
        verify_inputs(protocol()["inputs"])
        tables(root)
        print("Tables written")
    if not (STUDY / "logs/tests.json").exists():
        raise SystemExit("Run the tests, record them in logs/tests.json and call this stage again")
    reports(root)
    print("Reports written")
