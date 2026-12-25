"""Exploratory recovery study for G1, G2, G8 and G10 (configs/xids_recovery_v1.yaml). No holdout label is read.

    python scripts/run_xids_recovery.py inner g1|g10|g2|g8 [workers] [stage]   # score all candidates on inner groups; finished jobs are kept
    python scripts/run_xids_recovery.py choose                                 # apply the written selection rules, write manifests/frozen.json
    python scripts/run_xids_recovery.py outer g1|g10|g2|g8 [workers]           # score only the frozen choice on outer groups
    python scripts/run_xids_recovery.py integration                            # does the new G1 detector keep the supported properties?
"""
from __future__ import annotations

import json
import sys

from run_xids_completion import interval, load, risk_model
from run_xids_final import Detector, JointNet, Subset, baseline, data, dev_labels, features, np, pd, pool, split, torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

from src.xids.drift import Adwin, input_change
from src.xids.recovery import calibration as cal
from src.xids.recovery import drift_policy as drift
from src.xids.recovery import feature_alignment as align
from src.xids.recovery import risk_fusion as fusion
from src.xids.recovery.adaptation import FewLabel, coral
from src.xids.recovery.partitions import CFG, draw, eval_rows, label_rows, mask
from src.xids.risk import SIGNALS, aurc

HERE = data.OUT / "recovery_v1"
CACHE, TABLES, FROZEN = HERE / "cache", HERE / "tables", HERE / "manifests/frozen.json"
CROSS, SEEDS = {k: tuple(v) for k, v in CFG["directions"].items()}, CFG["seeds"]
DETECTORS = ("lightgbm", "net_full")


def score(y, h):
    h = np.asarray(h, bool)
    c = [int((h & (y == 1)).sum()), int((h & (y == 0)).sum()), int((~h & (y == 1)).sum()), int((~h & (y == 0)).sum())]
    return dict(macro_f1=drift.macro_f1(c), attack_recall=c[0] / max(c[0] + c[2], 1), fpr=c[1] / max(c[1] + c[3], 1), tp=c[0], fp=c[1], fn=c[2], tn=c[3])


def frozen(gap):
    return json.loads(FROZEN.read_text(encoding="utf-8"))[gap]


# G1 ------------------------------------------------------------------------------------------------------------------
def fit_g1(method, attacks, number, source, target, seed):
    lab, y = label_rows(target, seed, CFG["g1"]["target"]["labels"], attacks, number)
    b, (p, ys) = load(source, seed), split(source, seed)["train"]
    pick = np.random.default_rng([seed, number, 8]).choice(len(ys), 5000, replace=False)
    prior = lambda v: np.c_[b["net_full"].margin(v), b["lightgbm"].margin(v)]
    free = features(data.flows(target)[draw(target, "adapt", seed, 5000, 104)])
    return FewLabel(method, seed, prior).fit(features(data.flows(target)[lab]), y, features(p[pick]), ys[pick], free), y


def g1(job, part="inner"):
    exp, seed, method, attacks = job
    source, target = CROSS[exp]
    r = eval_rows(target, part, seed)
    x, y, out, b = features(data.flows(target)[r]), dev_labels(target)[r], [], load(source, seed)
    zero = max(score(y, b[n].predict(x) == 1)["macro_f1"] for n in DETECTORS)
    base = dict(experiment=exp, seed=seed, method=method, attacks=str(attacks), zero_shot=zero)
    for number in range(CFG["g1"]["draws"]):
        m, yl = fit_g1(method, attacks, number, source, target, seed)
        s = m.score(x)
        for kind, values in CFG["g1"]["policies"].items():
            for v in values:
                cut = cal.threshold(m.oof[yl == 0], kind, v)
                out.append(base | dict(draw=number, policy=kind, value=v, labelled_attacks=int(yl.sum()), feasible=cut is not None, **score(y, s >= (np.inf if cut is None else cut))))
    return out


def judge_g1(d):
    """One row per setting. A run is the mean over its label draws, as in the completion study."""
    k, t = ["method", "attacks", "policy", "value"], CFG["g1"]["target"]
    ok = lambda v: (v.attack_recall >= t["recall_min"]) & (v.fpr <= t["false_alarm_max"]) & (v.macro_f1 > v.zero_shot)
    r = d.groupby(k + ["experiment", "seed"])[["macro_f1", "attack_recall", "fpr", "zero_shot"]].mean()
    a = r.assign(ok=ok(r)).groupby(k).agg(runs_passed=("ok", "sum"), runs=("ok", "size"), worst_recall=("attack_recall", "min"), worst_fpr=("fpr", "max"), macro_f1=("macro_f1", "mean"))
    a["draws_passed"] = d.assign(ok=ok(d)).groupby(k).ok.mean()
    for e in CROSS:
        a[f"macro_f1_{e}"] = r.macro_f1.xs(e, level="experiment").groupby(k).mean()
    return a.sort_values(["runs_passed", "draws_passed", "macro_f1"], ascending=False).reset_index()


# G10 -----------------------------------------------------------------------------------------------------------------
def g10(job, part="inner"):
    """Train every model of one stream once and keep only counts. Policies are simulated from the counts."""
    name, kind, seed = job
    c, cfg, n = data.config()["drift"], data.config(), data.config()["drift"]["windows"]
    stamp = pd.read_parquet(data.POOL / f"{name}.parquet", columns=["time"]).time
    y, flows, train = dev_labels(name), data.flows(name), mask(name, "adapt")
    cut, rng = pd.Timestamp("2017-07-06" if name == "cic" else "2015-02-01"), np.random.default_rng(seed)
    reference, stream = np.flatnonzero((stamp < cut) & train), np.flatnonzero(stamp >= cut)
    chosen = rng.choice(reference, 60000, replace=False)
    tr, va = np.sort(chosen[:40000]), np.sort(chosen[40000:])
    xt, xv, take = features(flows[tr]), features(flows[va]), lambda b, k: np.sort(rng.choice(b, min(len(b), k), replace=False))
    calm = [input_change(xt, features(flows[take(b, c["rows_per_window"])])) for b in np.array_split(reference, n)]
    limit = {k: np.quantile([v[k] for v in calm], c["alarm_quantile"]) for k in ("psi", "ks")}
    fold, blocks = data.folds(name, tr), np.array_split(stream, n)
    windows = [take(b[train[b]], CFG["g10"]["rows_per_window"]) for b in blocks]
    past = [take(w, int(len(w) * CFG["g10"]["label_fraction"])) for w in windows]
    tests = {p: [take(b[mask(name, p)[b]], CFG["g10"]["score_rows"]) for b in blocks] for p in ("inner", "outer")}

    def fit(r, env, v):
        m = baseline("lightgbm", {"num_leaves": 63}, seed).fit(features(flows[r]), y[r]) if kind == "lightgbm" else JointNet(
            cfg["proposed"], cfg["proposed"]["variants"]["full"], seed).fit(flows[r], y[r], env)
        return Detector(kind, m).calibrate(features(flows[v]), y[v], seed)

    counts = lambda d, r: [score(y[r], d.predict(features(flows[r])) == 1)[k] for k in ("tp", "fp", "fn", "tn")]
    out = {k: np.zeros((n, n, 4)) for k in ("inner", "outer", "labelled")}
    model, adwin, existing, ks, error = fit(tr, fold, va), Adwin(), [], [], []
    static = model
    for m in range(n):
        if m:
            old = np.concatenate(past[:m])
            if np.bincount(y[old], minlength=2).min() >= 20:
                extra = np.repeat(old, 3)
                model = fit(np.r_[tr, extra], np.r_[fold, np.zeros(len(extra), int)], np.r_[va, extra])
        error.append(float((model.predict(xv) != y[va]).mean()))
        for t in range(m, n):
            out["labelled"][m, t] = counts(model, past[t])
            for p in ("inner", "outer"):
                out[p][m, t] = counts(model, tests[p][t])
        xw = features(flows[windows[m]])
        shift, changed = input_change(xt, xw), adwin.update(static.predict(xw) != y[windows[m]])
        existing.append(bool(shift["psi"] > limit["psi"] or changed))
        ks.append(bool(shift["ks"] > limit["ks"]))
    np.savez_compressed(CACHE / f"g10_stream_{name}_{kind}_{seed}.npz", existing=existing, ks=ks, error=error, **out)
    return [dict(dataset=name, model=kind, seed=seed, windows=n)]


def policies():
    out = {("static", False, "-"): dict(schedule=np.zeros(99, bool)), ("always", False, "-"): dict(schedule=np.ones(99, bool)), ("every_second_window", False, "-"): dict(schedule=np.arange(99) % 2 == 1)}
    for name, v in CFG["g10"]["policies"].items():
        for bucket in CFG["g10"]["variants"]["bucket"]:
            for deploy in CFG["g10"]["variants"]["deploy"]:
                out[name, bucket, deploy] = dict(use=v["use"], effect=v.get("effect", 0.0), bucket=bucket, deploy=deploy)
    return out


def judge_g10(part, only=None):
    rows = []
    for f in sorted(CACHE.glob("g10_stream_*.npz")):
        z, (name, kind, seed) = np.load(f), f.stem.replace("net_full", "net-full").split("_")[2:]
        for (policy, bucket, deploy), kw in policies().items():
            if only and [policy, bucket, deploy] != only and policy not in CFG["g10"]["comparators"] + ["existing"]:
                continue
            a, u = drift.simulate(z[part], z["labelled"], z["existing"], z["ks"], z["error"], **{"use": [], **kw})
            rows.append(dict(dataset=name, model=kind.replace("-", "_"), seed=int(seed), policy=policy, bucket=bucket, deploy=deploy, **drift.outcome(z[part], a, u, CFG["g10"]["extra"]["event_effect"])))
    d, key = pd.DataFrame(rows), ["policy", "bucket", "deploy"]
    if len(d) and d.groupby(key).size().nunique() != 1:
        raise SystemExit("Some streams are missing")
    m = d.groupby(key + ["dataset", "model"])[["macro_f1", "alarm_share", "events", "events_caught"]].agg(dict(macro_f1="mean", alarm_share="mean", events="sum", events_caught="sum")).reset_index()
    ref = {p: m[m.policy == p].set_index(["dataset", "model"]).macro_f1 for p in ("always", "static")}
    at = pd.MultiIndex.from_frame(m[["dataset", "model"]])
    m["gap"], m["gain"] = np.abs(ref["always"].reindex(at).to_numpy() - m.macro_f1), m.macro_f1 - ref["static"].reindex(at).to_numpy()
    t, s = CFG["g10"]["target"], []
    for k, v in m.groupby(key):
        share = v.groupby("dataset").alarm_share.mean()
        s.append(dict(zip(key, k)) | dict(conditions_met=int((v.gap <= t["macro_f1_gap_max"]).sum() + (share <= t["alarm_share_max"]).sum()), of=len(v) + len(share), worst_gap=v.gap.max(),
                                          alarm_share_cic=share.get("cic"), alarm_share_unsw=share.get("unsw"), events=int(v.events.sum()), event_recall=v.events_caught.sum() / max(v.events.sum(), 1)))
    return d, m, pd.DataFrame(s).sort_values(["conditions_met", "worst_gap", "event_recall"], ascending=[False, True, False]).reset_index(drop=True)


# G2 ------------------------------------------------------------------------------------------------------------------
def g2(job, part="inner"):
    source, seed = job
    b, s, ys, out = load(source, seed), split(source, seed), dev_labels(source), []
    fit = draw(source, "adapt", seed, 60000, 105, np.r_[s["rows"]["train"], s["rows"]["validation"], s["rows"]["dev"]])
    xf = features(data.flows(source)[fit])
    names = CFG["g2"]["candidates"] if part == "inner" else [frozen("g2")["candidate"]]
    for target in ("cic", "unsw"):
        r, (lab, yl) = eval_rows(target, part, seed), label_rows(target, seed, CFG["g2"]["labels"], "random", 0)
        x, y, xl = features(data.flows(target)[r]), dev_labels(target)[r], features(data.flows(target)[lab])
        few, _ = fit_g1("target_only", "random", 0, source, target, seed)
        for n in DETECTORS:
            m, d = risk_model(b, n, s, seed), b[n]
            hf, hl, h = d.predict(xf), d.predict(xl), d.predict(x)
            sf, sl, st = m.signals(xf), m.signals(xl), m.signals(x)
            wf, wl, wrong = (hf != ys[fit]).astype(int), (hl != yl).astype(int), (h != y).astype(int)
            el, e = np.abs(hl - few.oof), np.abs(h - few.score(x))
            by_source = int(np.argmin([aurc(v, wf) for v in sf.T]))
            by_label = fusion.best_single(sl, wl, by_source)
            with_expert = fusion.best_single(np.c_[sl, el], wl, by_source)
            all_signals = np.c_[st, e]
            for c, f in fusion.fit_scores(fusion.design(sf, d.margin(xf)), wf, fusion.design(sl, d.margin(xl)), wl, el, seed).items():
                if c not in names:
                    continue
                fused = f(fusion.design(st, d.margin(x)), e)
                row = dict(source=source, target=target, seed=seed, detector=n, candidate=c, labelled_errors=int(wl.sum()), aurc=aurc(fused, wrong))
                for tag, j in dict(original=by_source, fair=with_expert if c == "expert" else by_label).items():
                    lo, hi = fusion.compare(fused, all_signals[:, j], wrong, CFG["g2"]["bootstrap"], seed)
                    row |= {f"{tag}_single": [*SIGNALS, "expert"][j], f"{tag}_aurc": aurc(all_signals[:, j], wrong), f"{tag}_low": lo, f"{tag}_high": hi}
                out.append(row | dict(better=row["original_high"] < 0 and row["fair_high"] < 0, worse=row["original_low"] > 0 or row["fair_low"] > 0, better_original=row["original_high"] < 0, better_fair=row["fair_high"] < 0))
    return out


def judge_g2(d):
    weak = (d.source == "cic") & (d.target == "unsw")
    a = d.groupby("candidate").agg(wins=("better", "sum"), runs=("better", "size"), worse=("worse", "sum"), wins_original=("better_original", "sum"), wins_fair=("better_fair", "sum"), aurc=("aurc", "mean"))
    a["fewest_wins_of_a_detector"] = d.groupby(["candidate", "detector"]).better.sum().groupby("candidate").min()
    a["wins_cic_to_unsw"] = d[weak].groupby("candidate").better.sum()
    return a.sort_values(["wins", "wins_cic_to_unsw", "aurc"], ascending=[False, False, True]).reset_index()


# G8 ------------------------------------------------------------------------------------------------------------------
def g8(job, part="inner"):
    exp, seed = job
    source, target = CROSS[exp]
    s, (lab, yl), r = split(source, seed), label_rows(target, seed, CFG["g8"]["labels"], CFG["g8"]["labels"] // 2, 0), eval_rows(target, part, seed)
    raw = dict(train=features(s["train"][0]), valid=features(s["validation"][0]), label=features(data.flows(target)[lab]), test=features(data.flows(target)[r]))
    ys, yv, y, free = s["train"][1], s["validation"][1], dev_labels(target)[r], features(data.flows(target)[draw(target, "adapt", seed, 5000, 104)])
    want = CFG["g8"]["selectors"] if part == "inner" else [frozen("g8")["selector"]]
    use = CFG["g8"]["treatments"] if part == "inner" else sorted({"original", frozen("g8")["treatment"]})
    sets = {"all": np.arange(raw["train"].shape[1])} | {k: align.SELECTORS[k](raw["train"], ys, raw["label"], yl, seed) for k in want}
    forest = lambda: RandomForestClassifier(100, min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=1, random_state=seed)
    a, t = align.aligner(raw["train"], seed), align.aligner(free, seed)
    spaces = dict(original=raw, aligned=dict(train=a(raw["train"]), valid=a(raw["valid"]), label=t(raw["label"]), test=t(raw["test"])),
                  coral=raw | dict(train=coral(raw["train"], free), valid=coral(raw["valid"], free)))
    said, few = {}, np.random.default_rng([seed, 8]).choice(len(ys), 5000, replace=False)
    for k, cols in sets.items():
        for space, v in spaces.items():
            if space not in use and not (space == "original" and "threshold" in use):
                continue
            d = Detector(k, Subset(forest().fit(v["train"][:, cols], ys), cols))
            if space == "original":
                said["original", k] = d.calibrate(v["valid"], yv, seed).predict(v["test"]) == 1
            tag = "threshold" if space == "original" else space
            if tag in use:
                said[tag, k] = d.margin(v["test"]) >= cal.balanced_cut(yl, d.margin(v["label"]))
        if "pooled" in use:
            def both(i):
                return forest().fit(np.r_[raw["train"][few], raw["label"][i]][:, cols], np.r_[ys[few], yl[i]], sample_weight=np.r_[np.full(len(few), .2), np.full(len(i), 5000 / len(i))])
            oof = np.zeros(len(yl))
            for i, j in StratifiedKFold(5, shuffle=True, random_state=seed).split(raw["label"], yl):
                oof[j] = both(i).predict_proba(raw["label"][j][:, cols])[:, 1]
            said["pooled", k] = both(np.arange(len(yl))).predict_proba(raw["test"][:, cols])[:, 1] >= cal.balanced_cut(yl, oof)
    out, ends = [], lambda h, g: interval(y, h.astype(int), g.astype(int), CFG["g8"]["bootstrap"], seed)
    for (tag, k), h in said.items():
        same, first = (ends(h, said[tag, "all"]), ends(h, said["original", "all"])) if k != "all" else ((0, 0), (0, 0))
        out.append(dict(experiment=exp, seed=seed, treatment=tag, selector=k, columns=str(sets[k].tolist()), **score(y, h), macro_f1_all=score(y, said[tag, "all"])["macro_f1"], low_same=same[0], high_same=same[1],
                        low_original=first[0], win=bool(same[0] > 0 and first[0] > 0)))
    return out


def judge_g8(d):
    k = ["treatment", "selector"]
    a = d.groupby(k).agg(wins=("win", "sum"), runs=("win", "size"), macro_f1=("macro_f1", "mean"), macro_f1_all=("macro_f1_all", "mean"), worst_recall=("attack_recall", "min"), worst_fpr=("fpr", "max"))
    for e in CROSS:
        a[f"wins_{e}"] = d[d.experiment == e].groupby(k).win.sum()
        a[f"recall_{e}"] = d[d.experiment == e].groupby(k).attack_recall.mean()
    return a.sort_values(["wins", "macro_f1"], ascending=False).reset_index()


# Control ------------------------------------------------------------------------------------------------------------
def jobs(gap, stage=1):
    if gap == "g1":
        return [(e, s, m, a) for m in CFG["g1"][f"stage_{stage}"] for a in CFG["g1"]["attacks"] for e in CROSS for s in SEEDS]
    if gap == "g10":
        return [(n, k, s) for k in reversed(CFG["g10"]["models"]) for n in ("cic", "unsw") for s in SEEDS]
    return [(n, s) for n in ("cic", "unsw") for s in SEEDS] if gap == "g2" else [(e, s) for e in CROSS for s in SEEDS]


def keep(args):
    """Run one job, or read it if it is already finished."""
    gap, job, part = args
    torch.set_num_threads(1)
    path = CACHE / f"{part}_{gap}_{'_'.join(map(str, job))}.csv"
    if not path.exists():
        pd.DataFrame(globals()[gap](job, part)).to_csv(path.with_suffix(".tmp"), index=False)
        path.with_suffix(".tmp").replace(path)
        print(path.stem, flush=True)
    return str(path)


def read(part, gap):
    return pd.concat([pd.read_csv(f, dtype={"attacks": str}) for f in sorted(CACHE.glob(f"{part}_{gap}_*.csv"))], ignore_index=True)


def choose():
    if FROZEN.exists():
        raise SystemExit("The choice is already frozen.")
    out = {}
    d = read("inner", "g1")
    t = judge_g1(d)
    t.to_csv(TABLES / "g1_inner.csv", index=False)
    d.to_csv(TABLES / "g1_inner_runs.csv", index=False)
    natural = t[(t.attacks == "random") & (t.runs_passed == t.runs)]
    out["g1"] = (natural if len(natural) else t).iloc[0][["method", "attacks", "policy", "value"]].to_dict()
    d, m, t = judge_g10("inner")
    [v.to_csv(TABLES / f"g10_inner{k}.csv", index=False) for k, v in {"": t, "_cases": m, "_runs": d}.items()]
    p = t[~t.policy.isin(CFG["g10"]["comparators"])].iloc[0]
    out["g10"] = dict(policy=p.policy, bucket=bool(p.bucket), deploy=p.deploy)
    d = read("inner", "g2")
    t = judge_g2(d)
    [v.to_csv(TABLES / f"g2_inner{k}.csv", index=False) for k, v in {"": t, "_runs": d}.items()]
    out["g2"] = dict(candidate=t.candidate[0])
    d = read("inner", "g8")
    t = judge_g8(d)
    [v.to_csv(TABLES / f"g8_inner{k}.csv", index=False) for k, v in {"": t, "_runs": d}.items()]
    out["g8"] = t[t.selector != "all"].iloc[0][["treatment", "selector"]].to_dict()
    FROZEN.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


def outer(gap, workers):
    done = TABLES / f"{gap}_outer.csv"
    if done.exists():
        raise SystemExit("The outer groups were already scored for this gap.")
    c = frozen(gap)
    if gap == "g10":
        d, m, t = judge_g10("outer", [c["policy"], c["bucket"], c["deploy"]])
        m.to_csv(TABLES / "g10_outer_cases.csv", index=False)
    else:
        todo = [(e, s, m, c["attacks"]) for m in (c["method"], "target_only") for e in CROSS for s in SEEDS] if gap == "g1" else jobs(gap)
        pool([(gap, j, "outer") for j in todo], keep, workers)
        d = read("outer", gap)
        if gap == "g1":
            d = d[(d.policy == c["policy"]) & (d.value == c["value"])]
        t = globals()[f"judge_{gap}"](d)
    d.to_csv(TABLES / f"{gap}_outer_runs.csv", index=False)
    t.to_csv(done, index=False)
    print(t.round(4).to_string())


def integration():
    """Sensor errors (G4), entropy flag (G5) and valid attacks (G9) for the new G1 detector, with the original limits, on outer groups of the new network."""
    from src.xids.final import attack, auroc
    from src.xids.features import sensor_error
    c, out = frozen("g1"), []
    for exp, (source, target) in CROSS.items():
        for seed in SEEDS:
            m, yl = fit_g1(c["method"], c["attacks"], 0, source, target, seed)
            cut, r, y = cal.threshold(m.oof[yl == 0], c["policy"], c["value"]), eval_rows(target, "outer", seed), dev_labels(target)
            p = data.flows(target)[r]
            s, moved = m.score(features(p)), m.score(features(sensor_error(p, .05, .05, np.random.default_rng(seed))))
            f, wrong = lambda v: score(y[r], v >= cut)["macro_f1"], (s >= cut) != y[r]
            # entropy of the score after shifting the cut to one half; the flag limit is the 82% quantile of correct labelled flows
            half = lambda v: np.where(v < cut, .5 * v / cut, .5 + .5 * (v - cut) / (1 - cut))
            h = lambda v: -(np.clip(half(v), 1e-12, 1 - 1e-12) * np.log(np.clip(half(v), 1e-12, 1 - 1e-12)) + (1 - np.clip(half(v), 1e-12, 1 - 1e-12)) * np.log(1 - np.clip(half(v), 1e-12, 1 - 1e-12)))
            limit = np.quantile(h(m.oof)[(m.oof >= cut) == yl], .82)
            q = p[np.random.default_rng(seed).choice(np.flatnonzero(y[r] == 1), 300, replace=False)]
            found, res = m.score(features(q)) >= cut, attack(q, m.score, cut, 5.0, [50], seed)
            out.append(dict(experiment=exp, seed=seed, changed_by_sensor_error=float(((s >= cut) != (moved >= cut)).mean()), macro_f1_drop=f(s) - f(moved), entropy_auroc=auroc(wrong, h(s)), flagged_wrong=float((h(s) > limit)[wrong].mean()),
                            flagged_correct=float((h(s) > limit)[~wrong].mean()), attacks_kept=float(min((found & ~v).mean() for v in res.values()))))
            print(out[-1], flush=True)
    pd.DataFrame(out).to_csv(TABLES / "integration.csv", index=False)


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    step, rest = sys.argv[1], sys.argv[2:]
    if step == "inner":
        pool([(rest[0], j, "inner") for j in jobs(rest[0], int(rest[2]) if len(rest) > 2 else 1)], keep, int(rest[1]) if len(rest) > 1 else 6)
    elif step == "outer":
        outer(rest[0], int(rest[1]) if len(rest) > 1 else 6)
    else:
        {"choose": choose, "integration": integration}[step]()
