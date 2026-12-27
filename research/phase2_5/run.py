"""Phases 2, 3 and 5 on open development flows (protocol.json). usage: run.py smoke | run"""
from __future__ import annotations

import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy.spatial.distance import jensenshannon  # noqa: E402
from sklearn.feature_selection import mutual_info_classif  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.preprocessing import QuantileTransformer, StandardScaler  # noqa: E402

from src.utils.label_vault import assert_disjoint  # noqa: E402
from src.xids import data  # noqa: E402
from src.xids.features import features  # noqa: E402
from src.xids.final import attack_flows, dev_labels, groups, robust_recall, rows  # noqa: E402
from src.xids.models import Detector, Subset, baseline, metrics  # noqa: E402
from src.xids.robust import TunedNet  # noqa: E402

P = json.loads((Path(__file__).parent / "protocol.json").read_text(encoding="utf-8"))
OUT = ROOT / "results/phase2_5"
bce = torch.nn.functional.binary_cross_entropy_with_logits


def coral_loss(a, b):
    return ((torch.cov(a.T) - torch.cov(b.T)) ** 2).mean() + ((a.mean(0) - b.mean(0)) ** 2).mean()


def mmd_loss(a, b):
    a, b = a[:256], b[:256]
    z = torch.cat([a, b])
    d = torch.cdist(z, z) ** 2
    scale = d.detach().mean()
    k = sum(torch.exp(-d / (scale * s)) for s in (0.25, 0.5, 1, 2, 4))
    n = len(a)
    return k[:n, :n].mean() + k[n:, n:].mean() - 2 * k[:n, n:].mean()


class Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        ctx.w = w
        return x.clone()

    @staticmethod
    def backward(ctx, g):
        return -ctx.w * g, None


class Net(TunedNet):
    """The frozen study's network with optional domain, adversarial and calibration losses."""

    def __init__(self, seed, domain=None, l1=1.0, adversarial=0, calibration=0, own_scaling=False):
        super().__init__(P["network"], (1, 0, adversarial, 0), seed, search=P["adversarial_search_steps"], attack_only=True)
        self.domain, self.l1, self.l3, self.own_scaling, self.on_target = domain, l1, calibration, own_scaling, False

    def margin(self, x, scaler=None):
        return super().margin(x, scaler or (self.target_scaler if self.on_target and self.own_scaling else None))

    def fit(self, p, y, unlabelled, labelled=None, source=True):
        """p, y: source flows. unlabelled: target flows. labelled: (flows, labels) of the target. source=False ignores the source."""
        torch.manual_seed(self.seed)
        rng, b, cfg = np.random.default_rng(self.seed), self.weights[2], self.cfg
        self.scaler.fit(features(p if source else labelled[0]))
        self.target_scaler = QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=self.seed).fit(features(unlabelled))
        to_target = lambda v: torch.from_numpy(np.clip((self.target_scaler if self.own_scaling else self.scaler).transform(features(v)), -3, 3).astype(np.float32))
        balance = lambda t: torch.where(t == 1, len(t) / (2 * t.sum()), len(t) / (2 * (1 - t).sum()))
        x, t = self._scale(features(p)), torch.from_numpy(np.asarray(y, np.float32))
        w, xu = balance(t), to_target(unlabelled)
        if labelled is not None:
            xl, tl = to_target(labelled[0]), torch.from_numpy(np.asarray(labelled[1], np.float32))
            wl = balance(tl)
        h = cfg["hidden"]
        L, S = torch.nn.Linear, torch.nn.SiLU
        self.net = torch.nn.Sequential(L(x.shape[1], h), S(), L(h, h), S(), L(h, 1))
        critic = torch.nn.Sequential(L(h, h), S(), L(h, 1))
        params = list(self.net.parameters()) + (list(critic.parameters()) if self.domain == "dann" else [])
        optimizer = torch.optim.AdamW(params, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
        step, steps = 0, cfg["epochs"] * int(np.ceil(len(t) / cfg["batch"]))
        for epoch in range(cfg["epochs"]):
            xadv = self._scale(features(self._adversarial(p, np.asarray(y), epoch, rng))) if b else None
            for batch in torch.from_numpy(rng.permutation(len(t))).split(cfg["batch"]):
                loss = 0.0
                if source:
                    z = self.net[:4](x[batch])
                    out = self.net[4](z)[:, 0]
                    loss = (bce(out, t[batch], reduction="none") * w[batch]).mean()
                    if b:
                        loss = loss + b * (bce(self.net(xadv[batch])[:, 0], t[batch], reduction="none") * w[batch]).mean()
                    if self.l3:
                        loss = loss + self.l3 * ((torch.sigmoid(out) - t[batch]) ** 2 * w[batch]).mean()
                    if self.domain:
                        grow = 2 / (1 + np.exp(-10 * step / steps)) - 1
                        zu = self.net[:4](xu[torch.from_numpy(rng.integers(0, len(xu), len(batch)))])
                        if self.domain == "dann":
                            d = critic(Reverse.apply(torch.cat([z, zu]), self.l1 * grow))[:, 0]
                            loss = loss + bce(d, torch.cat([torch.zeros(len(z)), torch.ones(len(zu))]))
                        else:
                            loss = loss + self.l1 * grow * dict(coral=coral_loss, mmd=mmd_loss)[self.domain](z, zu)
                if labelled is not None:
                    loss = loss + (bce(self.net(xl)[:, 0], tl, reduction="none") * wl).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                step += 1
        return self


def cut_off(d, p, y):
    """Platt scaling and a 4% false alarm cut-off from the 250 cut-off labels."""
    m = d.margin(features(p))
    d.platt = LogisticRegression().fit(m[:, None], y)
    d.threshold = float(np.nextafter(np.quantile(d.platt.predict_proba(m[y == 0, None])[:, 1], 0.96, method="higher"), 2))
    return d


def ece(y, p, bins=15):
    k = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(y[k == i].mean() - p[k == i].mean()) * (k == i).mean() for i in range(bins) if (k == i).any()))


def parts(source, target, seed):
    rs, rt = rows(source, seed), rows(target, seed)
    assert_disjoint({k: np.unique(groups(target)[rt[k]]) for k in ("train", "validation", "dev")})
    fs, ft, ys, yt = data.flows(source), data.flows(target), dev_labels(source), dev_labels(target)
    pick = np.random.default_rng([seed, 31]).choice(rt["validation"], 500, replace=False)
    key = lambda v: pd.util.hash_pandas_object(pd.DataFrame(v[:, 1:]), index=False).to_numpy()
    s = dict(train=(fs[rs["train"]], ys[rs["train"]]), validation=(fs[rs["validation"]], ys[rs["validation"]]), dev=(fs[rs["dev"]], ys[rs["dev"]]),
             unlabelled=ft[rt["train"]], fit=(ft[pick[:250]], yt[pick[:250]]), cut=(ft[pick[250:]], yt[pick[250:]]),
             test=(ft[rt["dev"]], yt[rt["dev"]]), test_groups=groups(target)[rt["dev"]])
    s["fresh"] = ~np.isin(key(s["test"][0]), key(np.r_[s["unlabelled"], ft[pick], s["train"][0]]))
    s["attacks"] = attack_flows(target, rt["dev"], yt, seed)
    assert all((s[k][1] >= 0).all() for k in ("train", "validation", "dev", "fit", "cut", "test"))
    return s


def score(d, s, seed, target=True):
    if target:
        d.model.on_target = True
    p, y = s["test"]
    prob, f = d.probability(features(p)), s["fresh"]
    out = {k: v for k, v in metrics(y, prob, d.threshold).items() if k in ("macro_f1", "attack_recall", "fpr", "roc_auc", "pr_auc")}
    out |= dict(ece=ece(y, prob), fresh_flows=int(f.sum()), fresh_attacks=int(y[f].sum()))
    out |= {f"fresh_{k}": v for k, v in metrics(y[f], prob[f], d.threshold).items() if k in ("macro_f1", "attack_recall", "fpr")}
    before, after = robust_recall(d, s["attacks"], seed, budgets=[200])
    out |= dict(recall_after_attack=min(after.values()))
    d.model.on_target = False
    p, y = s["dev"]
    return out | dict(source_macro_f1=metrics(y, d.probability(features(p)), d.threshold)["macro_f1"])


def networks(job):
    source, target, seed, names = job
    torch.set_num_threads(1)
    s, out = parts(source, target, seed), []
    arms = {**P["arms"], **P["weak_arms"], "target_only": {}}
    for name, labels in names:
        start = time.perf_counter()
        only = name == "target_only"
        net = Net(seed, **arms[name]).fit(*s["train"], s["unlabelled"], s["fit"] if labels else None, source=not only)
        d = Detector(name, net)
        if labels:
            net.on_target = True
            cut_off(d, *s["cut"])
        else:
            d.calibrate(features(s["validation"][0]), s["validation"][1], seed)
        took = time.perf_counter() - start
        out.append(dict(source=source, target=target, seed=seed, arm=name, labels=labels, fit_seconds=took, **score(d, s, seed)))
    return out


def selectors(s, seed):
    x, y = features(s["train"][0]), s["train"][1]
    u, (pv, yv) = features(s["unlabelled"]), s["validation"]
    v, js, psi = features(pv), [], []
    for a, b in zip(x.T, u.T):
        edges = np.unique(np.quantile(np.r_[a, b], np.linspace(0, 1, 21)))
        edges = np.array([-0.5, 0.5, 1.5]) if len(edges) < 3 else edges
        h, g = (np.histogram(t, edges)[0] / len(t) + 1e-6 for t in (a, b))
        js.append(jensenshannon(h, g))
        psi.append(float(((g - h) * np.log(g / h)).sum()))
    full = baseline("lightgbm", {"num_leaves": 63}, seed).fit(x, y)
    rng = np.random.default_rng([seed, 32])
    base, drop = roc_auc_score(yv, full.predict_proba(v)[:, 1]), []
    for j in range(13):
        c = v.copy()
        c[:, j] = rng.permutation(c[:, j])
        drop.append(base - roc_auc_score(yv, full.predict_proba(c)[:, 1]))
    shap = np.abs(full.predict_proba(v[:5000], pred_contrib=True)[:, :13]).mean(0)
    z, count = StandardScaler().fit_transform(x), np.zeros(13)
    for _ in range(50):
        i = rng.choice(len(z), 5000, replace=False)
        count += np.abs(LogisticRegression(penalty="l1", solver="liblinear", C=0.01, class_weight="balanced").fit(z[i], y[i]).coef_[0]) > 1e-6
    mi = mutual_info_classif(x[:10000], y[:10000], random_state=seed)
    rank = lambda a: np.argsort(np.argsort(-np.asarray(a), kind="stable"))
    worth = dict(js=-np.array(js), psi=-np.array(psi), mutual_information=mi, permutation=drop, shap=shap, stability=count, domain_stable=-(rank(mi) + rank(-np.array(js))))
    sets = {k: np.sort(np.argsort(-np.asarray(w), kind="stable")[:P["phase3"]["size"]]) for k, w in worth.items()}
    return sets | {f"random_{i}": np.sort(rng.choice(13, P["phase3"]["size"], replace=False)) for i in range(P["phase3"]["random_sets"])}, full


def f1_weighted(y, h, w):
    tp, fp, fn, tn = (w @ ((y == a) & (h == b)) for a, b in ((1, 1), (0, 1), (1, 0), (0, 0)))
    return (2 * tp / np.maximum(2 * tp + fp + fn, 1) + 2 * tn / np.maximum(2 * tn + fp + fn, 1)) / 2


def feature_sets(job):
    source, target, seed = job
    s, out = parts(source, target, seed), []
    sets, full = selectors(s, seed)
    (p, y), xv, xt = s["test"], features(s["validation"][0]), features(s["test"][0])
    direction = lambda v, t: np.array([roc_auc_score(t, c) for c in v.T]) > 0.5
    # reads target dev labels: used only to describe the chosen sets, never to choose
    same = direction(features(s["train"][0]), s["train"][1]) == direction(xt, y)
    ids, inverse = np.unique(s["test_groups"], return_inverse=True)
    rng = np.random.default_rng([seed, 33])
    w = np.array([np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))[inverse] for _ in range(300)], float)
    reference = None
    for name, columns in {"all": np.arange(13), **sets}.items():
        model = full if name == "all" else baseline("lightgbm", {"num_leaves": 63}, seed).fit(features(s["train"][0])[:, columns], s["train"][1])
        d = Detector(name, Subset(model, columns)).calibrate(xv, s["validation"][1], seed)
        prob = d.probability(xt)
        h = (prob >= d.threshold).astype(int)
        if reference is None:
            reference = h
        gap = f1_weighted(y, h, w) - f1_weighted(y, reference, w)
        m = metrics(y, prob, d.threshold)
        own = metrics(s["dev"][1], d.probability(features(s["dev"][0])), d.threshold)["macro_f1"]
        out.append(dict(source=source, target=target, seed=seed, selector=name, columns=" ".join(map(str, columns)), same_direction_share=float(same[columns].mean()),
                        macro_f1=m["macro_f1"], attack_recall=m["attack_recall"], fpr=m["fpr"], roc_auc=m["roc_auc"], source_macro_f1=own,
                        gain=float(f1_weighted(y, h, np.ones(len(y))) - f1_weighted(y, reference, np.ones(len(y)))),
                        ci_low=float(np.quantile(gap, .025)), ci_high=float(np.quantile(gap, .975))))
    return out


def saved(job):
    """Runs one job once and keeps its rows, so that a stop loses nothing."""
    kind, *rest = job
    f = OUT / "parts" / ("_".join([kind, *map(str, rest[:3]), *(f"{n}-{k}" for n, k in (rest[3] if len(rest) > 3 else [])[:1])]) + ".json")
    if not f.exists():
        out = (networks if kind == "net" else feature_sets)(tuple(rest))
        f.write_text(json.dumps(out, default=lambda v: v.item()))
    return json.loads(f.read_text())


def run(smoke=False):
    (OUT / "parts").mkdir(parents=True, exist_ok=True)
    zero, some = [*P["arms"], *P["weak_arms"]], [*P["arms"], "target_only"]
    names = [(n, 0) for n in zero] + [(n, 500) for n in some]
    pairs = [(*d, k) for k in P["seeds"] for d in P["directions"]]
    if smoke:
        start = time.time()
        print(pd.DataFrame(networks((*pairs[0], [("dann_adversarial", 0), ("mmd", 500), ("own_scaling", 0), ("target_only", 500)]))).T.to_string(), time.time() - start)
        print(pd.DataFrame(feature_sets(pairs[0]))[["selector", "columns", "macro_f1", "roc_auc", "source_macro_f1"]].to_string(), time.time() - start)
        return
    if (OUT / "networks.csv").exists():
        raise SystemExit("Already run.")
    jobs = [(*p, names[i::3]) for p in pairs for i in range(3)]
    with ProcessPoolExecutor(4) as pool:
        sets, nets = pool.map(saved, [("set", *p) for p in pairs]), pool.map(saved, [("net", *j) for j in jobs])
        pd.DataFrame([r for d in sets for r in d]).to_csv(OUT / "feature_sets.csv", index=False)
        pd.DataFrame([r for d in nets for r in d]).to_csv(OUT / "networks.csv", index=False)
    print("done")


if __name__ == "__main__":
    run(sys.argv[1] == "smoke")
