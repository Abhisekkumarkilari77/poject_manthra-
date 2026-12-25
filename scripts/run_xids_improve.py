"""Exploratory study for G5, G6 and G11 (configs/xids_improve_v1.yaml). Writes only below results/xids/improve_v1. No holdout label is read.

    python scripts/run_xids_improve.py --stage preflight|smoke|g5|g6|g11|report [--workers 6]
"""
from __future__ import annotations

import argparse
import io
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import psutil  # noqa: E402
import yaml  # noqa: E402
from audit_xids_recovery import verify  # noqa: E402
from lightgbm import LGBMClassifier  # noqa: E402
from run_xids_final import NET, OUT, ROOT, Detector, data, dev_labels, features, groups, joblib, metrics, np, pd, pool, split, torch  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score  # noqa: E402
from sklearn.model_selection import GroupKFold, cross_val_predict  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

from src.utils.label_vault import file_sha256  # noqa: E402
from src.xids.explain import shapley  # noqa: E402
from src.xids.final import is_holdout  # noqa: E402
from src.xids.models import best_threshold  # noqa: E402
from src.xids.robust import TunedNet  # noqa: E402

CONFIG = ROOT / "configs/xids_improve_v1.yaml"
CFG = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
STUDY = ROOT / "results/xids/improve_v1"
SMOKE = os.environ.get("XIDS_IMPROVE_SMOKE")  # name of a throw-away folder; set only by the smoke stage
HERE = STUDY / "logs" / SMOKE if SMOKE else STUDY
if SMOKE:
    CFG["partition"]["rows"] = dict(fit=600, unlabelled=500, calibration=600, evaluation=1500)
    CFG["g5"]["bootstrap"], CFG["g11"]["bootstrap"], CFG["g11"]["epochs"], CFG["g6"]["flows"], CFG["g6"]["timing_repeats"] = 20, 20, 2, 500, 2
WAYS, SEEDS, DETECTORS = {k: tuple(v) for k, v in CFG["directions"].items()}, CFG["seeds"], CFG["detectors"]
_near: dict = {}


# Files ---------------------------------------------------------------------------------------------------------------
def new_file(path, root=None) -> Path:
    """A path below the study folder that does not exist yet."""
    root, path = Path(root or HERE).resolve(), Path(path)
    path = (path if path.is_absolute() else root / path).resolve()
    if not path.is_relative_to(root):
        raise PermissionError(f"{path} is outside {root}")
    if path.exists():
        raise FileExistsError(f"{path} exists and is never overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write(path, value, root=None) -> Path:
    path = new_file(path, root)
    tmp = path.with_name(path.name + ".tmp")
    if isinstance(value, pd.DataFrame):
        value.to_parquet(tmp, index=False) if path.suffix == ".parquet" else value.to_csv(tmp, index=False)
    elif path.suffix == ".joblib":
        joblib.dump(value, tmp, compress=3)
    else:
        tmp.write_text(value if isinstance(value, str) else json.dumps(value, indent=1, default=str), encoding="utf-8")
    tmp.rename(path)
    return path


# Data ----------------------------------------------------------------------------------------------------------------
def near(name):
    """Cluster id: flows that are equal in everything but duration share it."""
    if name not in _near:
        _near[name] = pd.util.hash_pandas_object(pd.DataFrame(data.flows(name)[:, 1:]), index=False).to_numpy(np.uint64)
    return _near[name]


def check_parts(parts, cluster, group, held):
    """Fails closed when a row, cluster or connection group occurs in two parts, or a holdout row in any."""
    where = {}
    for part, r in parts.items():
        if held[r].any():
            raise ValueError(f"{part} contains holdout rows")
        side = "fit" if part == "unlabelled" else part
        for kind, ids in (("row", r), ("cluster", cluster[r]), ("group", group[r])):
            for other, seen in where.get(kind, {}).items():
                if (other != side or kind == "row") and np.isin(ids, seen).any():
                    raise ValueError(f"{kind} shared by {other} and {part}")
        for kind, ids in (("row", r), ("cluster", cluster[r]), ("group", group[r])):
            old = where.setdefault(kind, {})
            old[side] = np.r_[old[side], ids] if side in old else ids
    return parts


def target_rows(name, seed):
    c, held, g = CFG["partition"], is_holdout(name), groups(name)
    bucket, out, used = pd.util.hash_array(near(name) ^ np.uint64(c["salt"])) % 10, {}, np.array([], np.uint64)
    for i, (part, n) in enumerate(c["rows"].items()):
        lo, hi = c["tenths"]["fit" if part == "unlabelled" else part]
        ok = np.flatnonzero(~held & (bucket >= lo) & (bucket < hi))
        if part == "unlabelled":
            ok = np.setdiff1d(ok, out["fit"])
        else:
            ok = ok[~np.isin(g[ok], used)]
        out[part] = np.random.default_rng([seed, i, 41]).choice(ok, n, replace=False)  # random order, so prefixes are nested label budgets
        used = np.unique(np.r_[used, g[out[part]]])
    return check_parts(out, near(name), g, held)


def labelled(name, rows):
    y = dev_labels(name)[rows]
    if (y < 0).any():
        raise ValueError("A holdout label was requested")
    return y


def source_model(source, seed, detector):
    d = joblib.load(OUT / f"models_{source}_{seed}.joblib")[detector]
    if hasattr(d.model, "set_params"):
        d.model.set_params(n_jobs=1)
    return d


def background(source, seed):
    p = split(source, seed)["train"][0]
    return features(p[np.random.default_rng([seed, 42]).choice(len(p), CFG["g5"]["background"], replace=False)])


# G5 ------------------------------------------------------------------------------------------------------------------
def entropy(p):
    q = np.clip(p, 1e-12, 1 - 1e-12)
    return -(q * np.log(q) + (1 - q) * np.log(1 - q))


def explanation_signals(phi):
    """Strength, conflict and spread. A flow with zero strength gets zero conflict and spread and a flag."""
    phi = np.asarray(phi, float)
    if not np.isfinite(phi).all():
        raise ValueError("Attributions contain NaN or infinite values")
    size = np.abs(phi)
    s = size.sum(1)
    zero, q = s <= 1e-12, size / np.where(s <= 1e-12, 1, s)[:, None]
    spread = -(q * np.log(np.where(q > 0, q, 1))).sum(1) / np.log(phi.shape[1])
    return pd.DataFrame(dict(strength=s, conflict=np.where(zero, 0, np.clip(1 - np.abs(phi.sum(1)) / np.where(zero, 1, s), 0, 1)),
                             spread=np.where(zero, 0, spread), zero_strength=zero.astype(float)))


def flag_threshold(score, wrong, limit):
    """Lowest cut-off whose false flags stay within the limit. Flows at the cut-off are flagged, so ties are decided the same way every time."""
    ok = np.sort(np.asarray(score, float)[~np.asarray(wrong, bool)])
    for t in np.unique(score):
        if (len(ok) - np.searchsorted(ok, t, "left")) / max(len(ok), 1) <= limit:
            return float(t)
    return float("inf")


def flag_metrics(score, wrong, t):
    """Undefined values are NaN, never 0 or 1."""
    score, wrong = np.asarray(score, float), np.asarray(wrong, bool)
    f, both = score >= t, 0 < wrong.sum() < len(wrong)
    div = lambda a, b: float(a / b) if b else np.nan
    return dict(auroc=float(roc_auc_score(wrong, score)) if both else np.nan, auprc=float(average_precision_score(wrong, score)) if both else np.nan,
                error_rate=float(wrong.mean()), error_recall=div((f & wrong).sum(), wrong.sum()), correct_flag_rate=div((f & ~wrong).sum(), (~wrong).sum()),
                flag_precision=div((f & wrong).sum(), f.sum()), flagged_share=float(f.mean()), flagged_wrong=int((f & wrong).sum()), missed_wrong=int((~f & wrong).sum()),
                flagged_correct=int((f & ~wrong).sum()), passed_correct=int((~f & ~wrong).sum()), reason="" if both else "only one class of decisions")


def cluster_weights(cluster, reps, seed):
    ids, inverse = np.unique(cluster, return_inverse=True)
    rng = np.random.default_rng([seed, 43])
    for _ in range(reps):
        yield np.bincount(rng.integers(len(ids), size=len(ids)), minlength=len(ids))[inverse]


def g5(job):
    way, seed, detector = job
    (source, target), c = WAYS[way], CFG["g5"]
    d, r, back = source_model(source, seed, detector), target_rows(target, seed), background(source, seed)
    t = {}
    for part in ("fit", "calibration", "evaluation"):
        x = features(data.flows(target)[r[part]])
        p = d.probability(x)
        t[part] = explanation_signals(shapley(d.margin, x, back, c["permutations"], seed)[0]).assign(
            entropy=entropy(p), uncertainty=1 - np.maximum(p, 1 - p), row=r[part], cluster=near(target)[r[part]],
            wrong=(p >= d.threshold).astype(int) != labelled(target, r[part]), attack=labelled(target, r[part]))
    fit, cal, ev = t["fit"], t["calibration"], t["evaluation"]
    if not 0 < fit.wrong.sum() < len(fit):
        raise ValueError("The fit part holds only one kind of decision")
    models, chosen = {}, {}
    for k, columns in c["sets"].items():
        make = lambda C: make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=1000))
        folds = GroupKFold(5)
        auc = [roc_auc_score(fit.wrong, cross_val_predict(make(C), fit[columns], fit.wrong, groups=fit.cluster, cv=folds, method="decision_function")) for C in c["C"]]
        chosen[k] = c["C"][int(np.argmax(auc))]
        m = make(chosen[k]).fit(fit[columns], fit.wrong)
        models[k] = lambda v, m=m, columns=columns: m.decision_function(v[columns])
    columns = c["sets"][c["tree"]["inputs"]]
    tree = DecisionTreeClassifier(max_depth=c["tree"]["max_depth"], min_samples_leaf=c["tree"]["min_samples_leaf"], class_weight="balanced", random_state=seed).fit(fit[columns], fit.wrong)
    models["T"], models["constant"] = lambda v: tree.predict_proba(v[columns])[:, 1], lambda v: np.zeros(len(v))
    base, rows, cuts, sub, scores = dict(direction=way, seed=seed, detector=detector), [], [], [], {}
    confident = float(cal.uncertainty.quantile(1 - c["confident"]))
    for k, f in models.items():
        a, scores[k] = f(cal), f(ev)
        cut = flag_threshold(a, cal.wrong, c["max_correct_flag_rate"])
        onc = flag_metrics(a, cal.wrong, cut)
        cuts.append(base | dict(set=k, C=chosen.get(k), threshold=cut, calibration_recall=onc["error_recall"], calibration_false_flags=onc["correct_flag_rate"],
                                feasible_on_calibration=bool(onc["error_recall"] >= c["min_error_recall"])))
        rows.append(base | dict(set=k) | flag_metrics(scores[k], ev.wrong, cut))
        for name, pick in (("confident", ev.uncertainty <= confident), ("unsure", ev.uncertainty > confident), ("attack", ev.attack == 1), ("normal", ev.attack == 0)):
            sub.append(base | dict(set=k, subgroup=name, flows=int(pick.sum())) | (flag_metrics(scores[k][pick], ev.wrong[pick], cut) if pick.any() else {}))
    draws = {k: [] for k in models if k != "constant"}
    for w in cluster_weights(ev.cluster.to_numpy(), c["bootstrap"], seed):
        for k in draws:
            draws[k].append(roc_auc_score(ev.wrong, scores[k], sample_weight=w))
    draws = {k: np.array(v) for k, v in draws.items()}
    for v in rows:
        if v["set"] in draws:
            v["auroc_low"], v["auroc_high"] = np.quantile(draws[v["set"]], [.025, .975])
    auc = {v["set"]: v["auroc"] for v in rows}
    pairs = [base | dict(comparison=f"{a} minus {b}", auroc_difference=auc[a] - auc[b], low=np.quantile(draws[a] - draws[b], .025), high=np.quantile(draws[a] - draws[b], .975))
             for a, b in c["comparisons"]]
    x = features(data.flows(target)[r["evaluation"][:1000]])
    again = explanation_signals(shapley(d.margin, x, back, c["permutations"], seed + 1)[0])
    stable = [base | dict(signal=s, rank_correlation_of_two_shap_runs=float(again[s].corr(ev[s][:1000], method="spearman")),
                          mean_wrong=float(ev[s][ev.wrong].mean()), mean_correct=float(ev[s][~ev.wrong].mean())) for s in ("strength", "conflict", "spread")]
    out = ev[["row", "wrong", "attack", "strength", "conflict", "spread", "entropy", "uncertainty"]].assign(**base, **{f"score_{k}": scores[k].astype(np.float32) for k in models})
    return dict(detector_metrics=rows, thresholds=cuts, subgroup_metrics=sub, ablations=pairs, shap_stability=stable, predictions=out)


# G6 ------------------------------------------------------------------------------------------------------------------
NEEDS = dict(random=(), entropy=("prediction",), uncertainty=("prediction",), combined=("prediction", "features"), oracle=("labels",), strength=("shap",))


def deployable(selector):
    """A policy that needs labels or an explanation of every flow cannot save anything in use."""
    if set(NEEDS[selector]) & {"labels", "shap"}:
        raise ValueError(f"{selector} is not a deployable selector")
    return selector


def cheap(x, p, threshold):
    return np.c_[x, entropy(p), np.abs(p - threshold), p >= threshold]


def risk_score(selector, x, p, threshold, model, seed):
    deployable(selector)
    if selector == "random":
        return np.random.default_rng([seed, 44]).random(len(p))
    if selector == "combined":
        return model.predict_proba(cheap(x, p, threshold))[:, 1]
    return entropy(p) if selector == "entropy" else 1 - np.maximum(p, 1 - p)


def select(score, ids, budget):
    """Positions of exactly floor(budget x N) flows with the highest risk. Equal risks are ordered by flow id."""
    return np.lexsort((ids, -np.asarray(score)))[:int(np.floor(budget * len(score) + 1e-9))]


def quiet(limit, patience=1800):
    """Wait until other programs use little CPU."""
    start = time.time()
    while (load := psutil.cpu_percent(5)) > limit:
        if time.time() - start > patience:
            raise RuntimeError(f"Other programs use {load:.0f}% of the CPU. Timing was not run")
        time.sleep(10)
    return load


def g6(job):
    way, seed, detector = job
    (source, target), c = WAYS[way], CFG["g6"]
    d, r, back = source_model(source, seed, detector), target_rows(target, seed), background(source, seed)
    base, x, wrong, p = dict(direction=way, seed=seed, detector=detector), {}, {}, {}
    for part in ("fit", "calibration", "evaluation"):
        ids = r[part][:c["flows"]]
        x[part] = features(data.flows(target)[ids])
        p[part] = d.probability(x[part])
        wrong[part] = (p[part] >= d.threshold).astype(int) != labelled(target, ids)
    if not 0 < wrong["fit"].sum() < len(wrong["fit"]):
        raise ValueError("The fit part holds only one kind of decision")
    model = LGBMClassifier(n_estimators=100, num_leaves=15, learning_rate=0.05, class_weight="balanced", n_jobs=1, random_state=seed, verbose=-1).fit(
        cheap(x["fit"], p["fit"], d.threshold), wrong["fit"])
    metric, picks, cut = [], [], {}
    for part in ("calibration", "evaluation"):
        ids = r[part][:c["flows"]]
        for s in c["selectors"]:
            score = risk_score(s, x[part], p[part], d.threshold, model, seed)
            for b in c["budgets"]:
                k = select(score, ids, b)
                if part == "calibration":
                    cut[s, b] = score[k[-1]]
                stream = score >= cut[s, b]
                errors = int(wrong[part].sum())
                share = lambda a: float(a / errors) if errors else np.nan
                metric.append(base | dict(part=part, selector=s, budget=b, explained=len(k), explained_share=len(k) / len(ids), errors=errors, error_coverage=share(wrong[part][k].sum()),
                                          best_possible_coverage=share(min(errors, len(k))), stream_share=float(stream.mean()), stream_coverage=share((stream & wrong[part]).sum())))
                if part == "evaluation":
                    picks.append(pd.DataFrame(base | dict(selector=s, budget=b, row=ids[k])))
    xe, ids, n = x["evaluation"], r["evaluation"][:c["flows"]], c["flows"]
    clock = time.perf_counter_ns

    def run(selector=None, budget=1.0, v=xe, i=ids):
        t = [clock()]
        prob = d.probability(v)
        t.append(clock())
        score = risk_score(selector, v, prob, d.threshold, model, seed) if selector else None
        t.append(clock())
        k = select(score, i, budget) if selector else np.arange(len(v))
        t.append(clock())
        phi = shapley(d.margin, v[k], back, CFG["g5"]["permutations"], seed)[0]
        t.append(clock())
        np.savez(io.BytesIO(), row=i, probability=prob, explained=i[k], attribution=phi)
        t.append(clock())
        return np.diff(t) / 1e9

    policies = [(None, 1.0)] + [(s, b) for s in c["selectors"] for b in c["budgets"]]
    for s, b in (policies[0], policies[-1]):
        run(s, b, xe[:200], ids[:200])
    timing, me = [], psutil.Process()
    for repeat in range(c["timing_repeats"]):
        before = quiet(c["max_other_cpu"]) if not SMOKE else np.nan
        for order, j in enumerate(np.random.default_rng([seed, repeat, 45]).permutation(len(policies))):
            s, b = policies[j]
            step = run(s, b)
            timing.append(base | dict(selector=s or "explain all", budget=b, repeat=repeat, order=order, **dict(zip(("inference", "screening", "selection", "explanation", "output"), step)),
                                      total=step.sum(), flows=n, explained=int(np.floor(b * n + 1e-9)), memory_mb=me.memory_info().rss / 1e6, other_cpu_percent=before))
    return dict(selection_metrics=metric, timing_raw=timing, selected_ids=pd.concat(picks))


# G11 -----------------------------------------------------------------------------------------------------------------
def coral(a, b):
    """Squared distance of two embedding covariance matrices, divided by 4 d^2."""
    if len(a) < 2 or len(b) < 2:
        return a.sum() * 0
    cov = lambda v: (v - v.mean(0)).T @ (v - v.mean(0)) / (len(v) - 1)
    return ((cov(a) - cov(b)) ** 2).sum() / (4 * a.shape[1] ** 2)


class AlignNet(TunedNet):
    """The project's network with class loss + lambda x (vrex or coral). Without coral it equals TunedNet exactly (tested)."""

    def __init__(self, cfg, method, lam, seed, epochs):
        super().__init__(cfg, (1, lam if method == "vrex" else 0, 0, 0), seed, epochs=epochs)
        self.method, self.lam = method, lam

    def fit(self, primitives, y, environment, free=None):
        labels = np.asarray(y)
        if not np.isin(labels, (0, 1)).all():
            raise ValueError("Masked holdout labels reached training")
        torch.manual_seed(self.seed)
        rng, other = np.random.default_rng(self.seed), np.random.default_rng([self.seed, 46])
        clean = features(primitives)
        self.scaler.fit(clean)
        x, y, env = self._scale(clean), torch.from_numpy(labels.astype(np.float32)), torch.from_numpy(np.asarray(environment))
        xf = self._scale(features(free)) if self.method == "coral" else None
        weight, h, nn = torch.where(y == 1, len(y) / (2 * y.sum()), len(y) / (2 * (1 - y).sum())), self.cfg["hidden"], torch.nn
        self.net = nn.Sequential(nn.Linear(x.shape[1], h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 1))
        params = list(self.net.parameters())
        optimizer = torch.optim.AdamW(params, lr=self.cfg["learning_rate"], weight_decay=self.cfg["weight_decay"])
        size = lambda v: float(torch.sqrt(sum((g ** 2).sum() for g in torch.autograd.grad(v, params, retain_graph=True, allow_unused=True) if g is not None)))
        self.history = []
        for epoch in range(self.cfg["epochs"]):
            total, note, n = dict(class_loss=0.0, general_loss=0.0), {}, 0
            for batch in torch.from_numpy(rng.permutation(len(y))).split(self.cfg["batch"]):
                inner = self.net[:4](x[batch])
                each = torch.nn.functional.binary_cross_entropy_with_logits(self.net[4](inner)[:, 0], y[batch], reduction="none") * weight[batch]
                main, extra = each.mean(), torch.zeros(())
                if self.method == "coral":
                    extra = coral(inner[env[batch] < 3], self.net[:4](xf[torch.from_numpy(other.integers(len(xf), size=self.cfg["batch"]))]))
                else:
                    extra = torch.stack([each[env[batch] == e].mean() for e in env.unique() if (env[batch] == e).any()]).var(unbiased=False)
                if not n:
                    note = dict(class_gradient=size(main), general_gradient=size(extra) if extra.requires_grad else 0.0)
                loss = main + self.lam * extra if self.lam else main
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                n += 1
                total["class_loss"] += float(main.detach())
                total["general_loss"] += float(extra.detach())
            self.history.append(dict(epoch=epoch, **{k: v / n for k, v in total.items()}, **note))
        if not np.isfinite(self.history[-1]["class_loss"]):
            raise FloatingPointError("Training diverged")
        return self


def g11(job):
    way, seed, budget, method, lam = job
    (source, target), c = WAYS[way], CFG["g11"]
    s, r, start = split(source, seed), target_rows(target, seed), time.perf_counter()
    lab = r["fit"][:budget]
    yl = labelled(target, lab)
    if budget and not 2 <= yl.sum() <= budget - 2:
        raise ValueError(f"Only {int(yl.sum())} attacks among {budget} labelled flows")
    p, y, env = *s["train"], data.folds(source, s["rows"]["train"])
    if budget:
        again = c["target_rows"] // budget
        p, y, env = np.r_[p, np.repeat(data.flows(target)[lab], again, 0)], np.r_[y, np.repeat(yl, again)], np.r_[env, np.full(budget * again, 3)]
    net = AlignNet(NET, method, lam, seed, c["epochs"]).fit(p, y, env, data.flows(target)[r["unlabelled"]])
    took = time.perf_counter() - start
    xv, yv = features(s["validation"][0]), s["validation"][1]
    d = Detector(method, net).calibrate(xv, yv, seed)
    xe, ye = features(data.flows(target)[r["evaluation"]]), labelled(target, r["evaluation"])
    me = d.margin(xe)
    if budget:
        k = r["calibration"][:c["calibration_labels"]]
        mc, yc = d.margin(features(data.flows(target)[k])), labelled(target, k)
        cut = best_threshold(yc, mc)
        choice = metrics(yc, mc, cut)["macro_f1"]
        decide = me >= cut
    else:
        cut, choice, decide = None, metrics(yv, d.probability(xv), d.threshold)["macro_f1"], d.predict(xe) == 1
    own = metrics(s["dev"][1], d.probability(features(s["dev"][0])), d.threshold)
    m = metrics(ye, decide.astype(float), 0.5)
    base = dict(direction=way, seed=seed, labels=budget, method=method, lam=lam)
    row = base | dict(labelled_attacks=int(yl.sum()), label_hash=str(pd.util.hash_array(np.sort(lab)).sum()) if budget else "", threshold_labels=c["calibration_labels"] if budget else 0,
                      choice_score=choice, macro_f1=m["macro_f1"], balanced_accuracy=m["balanced_accuracy"], attack_recall=m["attack_recall"], fpr=m["fpr"], auroc=float(roc_auc_score(ye, me)),
                      brier=float(brier_score_loss(ye, d.probability(xe))), attack_share=float(ye.mean()), tp=int((decide & (ye == 1)).sum()), fp=int((decide & (ye == 0)).sum()),
                      fn=int((~decide & (ye == 1)).sum()), tn=int((~decide & (ye == 0)).sum()), own_macro_f1=own["macro_f1"], own_recall=own["attack_recall"], own_fpr=own["fpr"],
                      embedding_spread=float(net.net[:4](net._scale(xe)).detach().std(0).mean()), epochs=c["epochs"], stop="fixed number of epochs", train_seconds=took)
    tag = f"{way}_{seed}_{budget}_{method}_{lam}"
    write(f"models/g11_{tag}.joblib", dict(state=net.net.state_dict(), scaler=net.scaler, target_threshold=cut, source_threshold=d.threshold, config=base))
    return dict(metrics=[row], training_curves=[base | h for h in net.history], predictions=dict(base=base, row=r["evaluation"], score=me.astype(np.float32), decide=decide),
                label_subsets=[dict(direction=way, seed=seed, labels=budget, rows=lab.tolist())] if method == "control" else [])


# Running -------------------------------------------------------------------------------------------------------------
def jobs(stage):
    if stage != "g11":
        return [(w, s, d) for d in DETECTORS for w in WAYS for s in SEEDS]
    c = CFG["g11"]
    return [(w, s, b, m, v) for b in (250, 0, 500, 100) for w in WAYS for s in SEEDS for m, v in [("control", 0.0)] + [(m, v) for m in (c["candidate"], c["extra"]) for v in c["lambda_grid"]]]


def identity():
    return dict(config=file_sha256(CONFIG), code=file_sha256(__file__))


def attempt(stage, job):
    """Finished jobs are kept if configuration and code are the same. A failure is recorded, never replaced by a number."""
    torch.set_num_threads(1)
    tag = "_".join(map(str, job))
    path = HERE / stage / "runs" / f"{tag}.joblib"
    if path.exists():
        if joblib.load(path)["identity"] != identity():
            raise RuntimeError(f"{path.name} was made with another configuration or code")
        return dict(stage=stage, run=tag, status="completed", seconds=0.0, error="")
    start = time.perf_counter()
    try:
        out = globals()[stage](job)
        write(path, dict(identity=identity(), finished=datetime.now(timezone.utc).isoformat(), output=out))
        status, error = "completed", ""
    except Exception as e:  # noqa: BLE001
        status, error = "infeasible" if isinstance(e, ValueError) and "Only" in str(e) or "only one" in str(e) else "failed", f"{type(e).__name__}: {e}"
        with (HERE / "logs" / "failures.log").open("a", encoding="utf-8") as f:
            f.write(f"{datetime.now(timezone.utc).isoformat()} {stage} {tag}\n{traceback.format_exc()}\n")
    print(stage, tag, status, f"{time.perf_counter() - start:.0f}s", error, flush=True)
    return dict(stage=stage, run=tag, status=status, seconds=time.perf_counter() - start, error=error)


def collect(stage, expected=None):
    """Outputs of finished runs and one inventory row for every expected run."""
    out, rows = {}, []
    for job in expected or jobs(stage):
        tag = "_".join(map(str, job))
        path = HERE / stage / "runs" / f"{tag}.joblib"
        rows.append(dict(stage=stage, run=tag, status="completed" if path.exists() else "missing or failed"))
        if path.exists():
            for k, v in joblib.load(path)["output"].items():
                out.setdefault(k, []).append(pd.DataFrame(v) if isinstance(v, list) else v)
    return {k: v if isinstance(v[0], dict) else pd.concat(v, ignore_index=True) for k, v in out.items()}, pd.DataFrame(rows)


def inputs():
    files = [data.POOL / f"{n}{e}" for n in ("cic", "unsw") for e in (".parquet", "_y.npy")] + [OUT / f"models_{n}_{s}.joblib" for n in ("cic", "unsw") for s in SEEDS]
    return {p.relative_to(ROOT).as_posix(): file_sha256(p) for p in files}


def verify_inputs(expected, now=None):
    now = now or inputs()
    changed = [k for k, v in expected.items() if now.get(k) != v]
    if changed:
        raise RuntimeError(f"Inputs changed: {changed}")
    n, bad = verify()
    if bad:
        raise RuntimeError(f"Locked files changed: {bad}")
    return n


def preflight():
    n, bad = verify()
    if bad:
        raise SystemExit(f"Locked files changed: {bad}")
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, encoding="utf-8").stdout.strip()
    packages = {m: __import__(m).__version__ for m in ("numpy", "pandas", "sklearn", "lightgbm", "torch")}
    parts = []
    for name in ("cic", "unsw"):
        for seed in SEEDS:
            r = target_rows(name, seed)
            stamp = pd.read_parquet(data.POOL / f"{name}.parquet", columns=["time"]).time.to_numpy()
            for part, v in r.items():
                parts.append(dict(target=name, seed=seed, part=part, flows=len(v), attacks=None if part == "unlabelled" else int(labelled(name, v).sum()), clusters=len(np.unique(near(name)[v])),
                                  groups=len(np.unique(groups(name)[v])), first=str(stamp[v].min()), last=str(stamp[v].max()), rows_sha=str(pd.util.hash_array(np.sort(v)).sum())))
            write(f"manifests/rows_{name}_{seed}.parquet", pd.concat([pd.DataFrame(dict(row=v, part=k, cluster=near(name)[v], group=groups(name)[v])) for k, v in r.items()]))
    write("manifests/partitions.csv", pd.DataFrame(parts))
    from src.xids.features import NAMES
    write("manifests/protocol.json", dict(
        frozen_at=datetime.now(timezone.utc).isoformat(), **identity(), locked_files=n, locked_files_changed=0, inputs=inputs(), features=NAMES, git_head=git("rev-parse", "HEAD"),
        dirty_tracked_files=[v for v in git("status", "--porcelain", "-uno").splitlines()], python=platform.python_version(), platform=platform.platform(), processor=platform.processor(),
        cores=psutil.cpu_count(), memory_gb=round(psutil.virtual_memory().total / 1e9, 1), gpu=torch.cuda.is_available(), threads_per_process=1, packages=packages,
        independent_holdout="none: every comparable holdout label was opened by an earlier study"))
    print(pd.DataFrame(parts).to_string())


def run_stage(stage, workers):
    manifest = json.loads((STUDY / "manifests/protocol.json").read_text(encoding="utf-8"))
    if manifest["config"] != identity()["config"]:
        raise SystemExit("The configuration changed after preflight. Use a new study version")
    verify_inputs(manifest["inputs"])
    (HERE / "logs").mkdir(parents=True, exist_ok=True)
    todo, start = jobs(stage), time.time()
    if SMOKE:
        todo = {"g5": todo[:1] + todo[-1:], "g6": todo[:1], "g11": [j for j in todo if j[1] == 11 and j[2] == 250 and j[4] in (0.0, 0.1)][:3]}[stage]
    if stage == "g6":
        done = [attempt(stage, j) for j in todo]  # one at a time, nothing else beside it
    else:
        done = pool(todo, partial(attempt, stage), workers)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    write(f"logs/{stage}_{stamp}.csv", pd.DataFrame(done))
    verify_inputs(manifest["inputs"])
    print(stage, pd.DataFrame(done).status.value_counts().to_dict(), f"{time.time() - start:.0f}s", flush=True)
    return all(v["status"] == "completed" for v in done)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--config", default=str(CONFIG))
    a.add_argument("--stage", required=True, choices=["preflight", "smoke", "g5", "g6", "g11", "report"])
    a.add_argument("--workers", type=int, default=6)
    a = a.parse_args()
    if Path(a.config).resolve() != CONFIG:
        raise SystemExit("This runner belongs to configs/xids_improve_v1.yaml")
    if a.stage == "preflight":
        return preflight()
    if a.stage == "report":
        from report_xids_improve import main as report
        return report()
    if a.stage == "smoke":
        env = os.environ | dict(XIDS_IMPROVE_SMOKE="smoke_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
        codes = [subprocess.run([sys.executable, __file__, "--stage", s, "--workers", "3"], env=env).returncode for s in ("g5", "g6", "g11")]
        sys.exit(max(codes))
    sys.exit(0 if run_stage(a.stage, a.workers) else 1)


if __name__ == "__main__":
    main()
