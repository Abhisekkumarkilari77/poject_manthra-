"""Robustness, drift and explanation stages. Run after `run_xids.py lock`.

    python scripts/run_xids_analysis.py adversarial --seed 11
    python scripts/run_xids_analysis.py explain --seed 11
    python scripts/run_xids_analysis.py drift --dataset cic
"""
from __future__ import annotations

import argparse

from run_xids import data, features, labels, load, np, pd  # noqa: E402

from lightgbm import LGBMClassifier  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from src.xids.drift import Adwin, input_change, relation_change  # noqa: E402
from src.xids.explain import rowwise, shapley  # noqa: E402
from src.xids.features import NAMES, noise, perturb, valid_change  # noqa: E402
from src.xids.models import Detector, JointNet, baseline, metrics  # noqa: E402

COMPARED = ["lightgbm", "lightgbm_defended", "net_base", "net_full"]
LOCK = data.OUT / "lock.json"


def attack(p, score, threshold, strength, budgets, seed):
    """Score-guided search and decision-only search with the same query budget. Returns evaded masks."""
    rng, n = np.random.default_rng(seed), len(p)
    best, best_score = p.copy(), score(features(p))
    flipped, out = np.zeros(n, bool), {}
    for query in range(1, max(budgets) + 1):
        # score-guided: explore from the original first, then refine the best change found
        candidate = perturb(p if query <= max(budgets) // 4 or query % 2 else best, strength if query <= 50 else strength ** 0.3, rng)
        allowed = valid_change(p, candidate, strength)
        candidate[~allowed] = p[~allowed]
        s = score(features(candidate))
        better = s < best_score
        best[better], best_score[better] = candidate[better], s[better]
        random_change = perturb(p, strength, rng)  # decision-only: independent random valid changes
        assert valid_change(p, random_change, strength).all() and valid_change(p, best, strength).all()
        flipped |= score(features(random_change)) < threshold
        if query in budgets:
            out["score", query], out["decision", query] = best_score < threshold, flipped.copy()
    return out


def adversarial(seed):
    cfg, rows = data.config(), []
    a = cfg["adversarial"]
    for exp, (source, target) in cfg["experiments"].items():
        bundle, _ = load(source, seed)
        test = data.partitions(target, seed)["test"]
        y = labels(target).open(LOCK)[test]
        p = data.flows(target)[np.sort(np.random.default_rng(seed).choice(test[y == 1], a["flows"], replace=False))]
        held = data.partitions(source, seed)["validation"]  # the surrogate never sees the deployed models' training rows
        surrogate = LGBMClassifier(n_estimators=100, class_weight="balanced", n_jobs=2, verbose=-1, random_state=seed).fit(
            features(data.flows(source)[held]), labels(source).open(LOCK)[held])
        for level, strength in a["strengths"].items():
            rng = np.random.default_rng([seed, 1])
            tries = [perturb(p, strength, rng) for _ in range(a["transfer_candidates"])]
            scored = np.array([surrogate.predict_proba(features(t))[:, 1] for t in tries]).argmin(0)
            transferred = np.array(tries)[scored, np.arange(len(p))]
            for name in COMPARED:
                d = bundle[name]
                found = d.probability(features(p)) >= d.threshold
                result = {("transfer", 0): d.probability(features(transferred)) < d.threshold,
                          **attack(p, d.probability, d.threshold, strength, a["budgets"], seed)}
                for (kind, budget), evaded in result.items():
                    rows.append(dict(experiment=exp, seed=seed, model=name, strength=level, attack=kind, queries=budget,
                                     detected_before=int(found.sum()), recall_before=found.mean(), recall_after=(found & ~evaded).mean(),
                                     evasion_of_detected=(evaded & found).sum() / found.sum() if found.any() else np.nan))
        print("adversarial", exp, seed, flush=True)
    pd.DataFrame(rows).to_csv(data.OUT / f"adversarial_{seed}.csv", index=False)


def explain(seed):
    cfg, rows, importance = data.config(), [], []
    e = cfg["explanation"]
    for exp, (source, target) in cfg["experiments"].items():
        bundle, _ = load(source, seed)
        rng = np.random.default_rng(seed)
        train = data.partitions(source, seed)["train"]
        source_flows, source_y = data.flows(source), np.load(data.POOL / f"{source}_y.npy")
        background = features(source_flows[rng.choice(train, 200, replace=False)])
        test = data.partitions(target, seed)["test"]
        y = labels(target).open(LOCK)[test]
        half = e["flows"] // 2
        pick = np.sort(np.r_[rng.choice(test[y == 1], half, replace=False), rng.choice(test[y == 0], half, replace=False)])
        p, truth = data.flows(target)[pick], labels(target).open(LOCK)[pick]
        x = features(p)
        changed = {"noise": features(noise(p, e["noise"], rng)),
                   "valid_change_mild": features(perturb(p, cfg["adversarial"]["strengths"]["mild"], rng)),
                   "valid_change_strong": features(perturb(p, cfg["adversarial"]["strengths"]["strong"], rng))}
        shuffled = rng.choice(train, 10000, replace=False)
        y_random = rng.permutation(source_y[shuffled])
        for name in COMPARED:
            d = bundle[name]
            values = lambda v, s=seed, m=d: shapley(m.margin, v, background, e["permutations"], s)
            phi, base = values(x)
            margin = d.margin(x)
            correct = d.predict(x) == truth
            common = dict(experiment=exp, seed=seed, model=name)
            top = np.argsort(-np.abs(phi), axis=1)[:, :e["top_k"]]
            middle, drop = np.median(background, axis=0), {}
            for kind in ("top", "random"):
                z, cols = x.copy(), top if kind == "top" else np.argsort(rng.random(phi.shape), axis=1)[:, :e["top_k"]]
                np.put_along_axis(z, cols, middle[cols], axis=1)
                drop[kind] = float(np.abs(margin - d.margin(z)).mean())
            if name.startswith("lightgbm"):
                random_model = Detector("r", baseline("lightgbm", {"num_leaves": 15}, seed).fit(features(source_flows[shuffled]), y_random))
            else:
                random_model = Detector("r", JointNet({**cfg["proposed"], "epochs": 5}, (0, 0, 0), seed).fit(source_flows[shuffled], y_random, np.zeros(10000, int)))
            size = np.abs(phi).sum(1)
            rows.append(dict(**common, condition="reliability", additivity_error=float(np.abs(phi.sum(1) + base - margin).max()),
                             sampling_cosine=rowwise(phi, values(x, seed + 1)[0])["cosine"],
                             random_label_cosine=rowwise(phi, values(x, seed, random_model)[0])["cosine"],
                             deletion_top3=drop["top"], deletion_random3=drop["random"],
                             strength_correct=float(size[correct].mean()) if correct.any() else np.nan,
                             strength_wrong=float(size[~correct].mean()) if (~correct).any() else np.nan))
            for condition, z in changed.items():
                same = d.predict(z) == d.predict(x)
                rows.append(dict(**common, condition=condition, **rowwise(phi, values(z)[0]), same_prediction=float(same.mean())))
            third = len(x) // 3
            early, late = np.abs(phi[:third]).mean(0), np.abs(phi[-third:]).mean(0)
            rows.append(dict(**common, condition="early_vs_late_flows", spearman=float(spearmanr(early, late).statistic)))
            importance += [dict(**common, feature=f, mean_abs_shap=v) for f, v in zip(NAMES, np.abs(phi).mean(0))]
        print("explain", exp, seed, flush=True)
    pd.DataFrame(rows).to_csv(data.OUT / f"explanation_{seed}.csv", index=False)
    pd.DataFrame(importance).to_csv(data.OUT / f"importance_{seed}.csv", index=False)


def drift(name):
    cfg, rows, windows_log = data.config(), [], []
    c = cfg["drift"]
    time = pd.read_parquet(data.POOL / f"{name}.parquet", columns=["time"]).time
    y, flows = labels(name).open(LOCK).astype(int), data.flows(name)
    split = pd.Timestamp("2017-07-06" if name == "cic" else "2015-02-01")
    reference, stream = np.flatnonzero(time < split), np.flatnonzero(time >= split)
    for seed in cfg["seeds"]:
        rng = np.random.default_rng(seed)
        chosen = rng.choice(reference, cfg["rows"]["train"] + cfg["rows"]["validation"], replace=False)
        tr, va = np.sort(chosen[:cfg["rows"]["train"]]), np.sort(chosen[cfg["rows"]["train"]:])
        xt = features(flows[tr])
        draw = lambda block: np.sort(rng.choice(block, min(len(block), c["rows_per_window"]), replace=False))
        quiet = [draw(b) for b in np.array_split(reference, c["windows"])]
        null = []
        for w in quiet:
            r, _ = relation_change(xt[:, :5], y[tr], features(flows[w])[:, :5], y[w])
            null.append({**input_change(xt, features(flows[w])), "relation": r})
        limits = pd.DataFrame(null).quantile(c["alarm_quantile"])
        blocks = [draw(b) for b in np.array_split(stream, c["windows"])]
        fold = data.folds(name, tr)

        def build(kind, p, target, environment):
            if kind == "lightgbm":
                return baseline("lightgbm", {"num_leaves": 63}, seed).fit(features(p), target)
            return JointNet(cfg["proposed"], cfg["proposed"]["variants"]["full"], seed).fit(p, target, environment)

        for kind in ("lightgbm", "net_full"):
            static = Detector(kind, build(kind, flows[tr], y[tr], fold)).calibrate(features(flows[va]), y[va], seed)
            detectors = {s: static for s in ("static", "recalibrate", "retrain_always", "retrain_on_alarm")}
            adwin, past, alarmed = Adwin(), [], False
            for t, w in enumerate(blocks):
                xw, yw = features(flows[w]), y[w]
                if past:  # only labels from earlier windows may be used
                    old = np.concatenate(past)
                    enough = np.bincount(y[old], minlength=2).min() >= 20
                    if enough:
                        fresh = Detector(kind, static.model)
                        detectors["recalibrate"] = fresh.calibrate(features(flows[old]), y[old], seed)
                        rows_all = np.r_[tr, np.repeat(old, 3)]
                        model = Detector(kind, build(kind, flows[rows_all], y[rows_all], np.r_[fold, np.zeros(3 * len(old), int)]))
                        mixed = np.r_[va, np.repeat(old, 3)]
                        model.calibrate(features(flows[mixed]), y[mixed], seed)
                        detectors["retrain_always"] = model
                        if alarmed:
                            detectors["retrain_on_alarm"] = model
                change = input_change(xt, xw)
                relation, cover = relation_change(xt[:, :5], y[tr], xw[:, :5], yw)
                error = adwin.update(static.predict(xw) != yw)
                alarmed = change["psi"] > limits.psi or error
                both = 0 < yw.mean() < 1
                windows_log.append(dict(dataset=name, seed=seed, model=kind, window=t, start=str(time.iloc[w[0]]), attack_share=yw.mean(), **change,
                                        **{k + "_alarm": bool(change[k] > limits[k]) for k in change}, relation_change=relation, shared_cells=cover,
                                        relation_alarm=bool(relation > limits.relation), adwin_alarm=error))
                for strategy, d in detectors.items():
                    h = d.predict(xw)
                    rows.append(dict(dataset=name, seed=seed, model=kind, strategy=strategy, window=t, tp=int((h & yw).sum()), fp=int((h & (1 - yw)).sum()),
                                     fn=int(((1 - h) & yw).sum()), tn=int(((1 - h) & (1 - yw)).sum()),
                                     macro_f1=f1_score(yw, h, average="macro") if both else np.nan))
                past.append(np.sort(rng.choice(w, int(len(w) * c["label_fraction"]), replace=False)))
            m = metrics(y[va], static.probability(features(flows[va])), static.threshold)
            rows.append(dict(dataset=name, seed=seed, model=kind, strategy="reference", window=-1, macro_f1=m["macro_f1"]))
            print("drift", name, seed, kind, flush=True)
    pd.DataFrame(rows).to_csv(data.OUT / f"drift_{name}.csv", index=False)
    pd.DataFrame(windows_log).to_csv(data.OUT / f"drift_windows_{name}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["adversarial", "explain", "drift"])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--dataset")
    a = parser.parse_args()
    drift(a.dataset) if a.stage == "drift" else {"adversarial": adversarial, "explain": explain}[a.stage](a.seed)
