"""Step 1 of PLAN.md: is recall 0.80 at 5% false alarms reachable with the 13 inputs? usage: reach.py one NETWORK | judge"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data  # noqa: E402

HERE = data.HERE
OUT = HERE / "results/step1"
LIMIT = 0.05


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_lock():
    for name, want in json.loads((HERE / "results/lock.json").read_text()).items():
        assert sha(HERE / name) == want, f"{name} was changed after the lock"


def best_recall(y, score, limit=LIMIT):
    """(highest recall with a false alarm rate of at most `limit`, its threshold). Alarm when score >= threshold."""
    order = np.argsort(-score, kind="stable")
    s, t = score[order], y[order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]  # flows with equal scores stand or fall together
    tp, fp = np.cumsum(t)[last], np.cumsum(1 - t)[last]
    ok = np.flatnonzero(fp <= limit * (y == 0).sum())
    if not len(ok) or not y.sum():
        return 0.0, np.inf
    return float(tp[ok[-1]] / y.sum()), float(s[last[ok[-1]]])


def equal_input_limit(x, y):
    """Best recall of any rule on these inputs: flows with equal inputs share one answer, chosen with their true labels known."""
    _, code = np.unique(x, axis=0, return_inverse=True)
    share = np.bincount(code, y) / np.bincount(code)
    return best_recall(y, share[code])[0]


def models(seed):
    from lightgbm import LGBMClassifier
    from sklearn.ensemble import RandomForestClassifier
    return dict(forest=RandomForestClassifier(200, min_samples_leaf=2, class_weight="balanced", n_jobs=2, random_state=seed),
                lightgbm=LGBMClassifier(n_estimators=300, num_leaves=63, learning_rate=0.05, min_child_samples=20, class_weight="balanced",
                                        n_jobs=1, deterministic=True, random_state=seed, verbose=-1))


def one(name, settings):
    t, rows = data.table(name), []
    for seed in settings["seeds"]:
        a, b = data.split(t, seed, settings["train_flows"], settings["scored_flows"])
        assert not set(t["group"][a]) & set(t["group"][b])
        x, y, xs, ys, family = t["x"][a], t["y"][a], t["x"][b], t["y"][b], t["family"][b]
        seen = {r.tobytes() for r in x}
        new = np.array([r.tobytes() not in seen for r in xs])
        limit = equal_input_limit(xs, ys)
        for model, m in models(seed).items():
            score = m.fit(x, y).predict_proba(xs)[:, 1]
            recall, cut = best_recall(ys, score)
            alarm = score >= cut
            rows.append(dict(
                network=name, seed=seed, model=model, recall=recall, false_alarms=float(alarm[ys == 0].mean()), train=len(a),
                train_attacks=int(y.sum()), scored=len(b), scored_attacks=int(ys.sum()), equal_input_limit=limit,
                new_share=float(new.mean()), recall_new=best_recall(ys[new], score[new])[0],
                by_type={f: [int((family == f).sum()), float(alarm[family == f].mean())] for f in np.unique(family[ys == 1])}))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(name, "done", flush=True)


def verdict(rows, settings):
    values = {}
    for n in settings["networks"]:
        per = {m: np.mean([r["recall"] for r in rows if r["network"] == n and r["model"] == m]) for m in ("forest", "lightgbm")}
        values[n] = float(max(per.values()))
    low = [n for n, v in values.items() if v < settings["too_low"]]
    return dict(best_recall=values, too_low=low, go_on=len(low) < settings["stop_if_networks_too_low"])


if __name__ == "__main__":
    check_lock()
    chosen = json.loads((HERE / "settings.json").read_text(encoding="utf-8"))["step1"]
    if sys.argv[1] == "one":
        one(sys.argv[2], chosen)
    else:
        got = [r for n in chosen["networks"] for r in json.loads((OUT / f"{n}.json").read_text())]
        assert len(got) == len(chosen["networks"]) * len(chosen["seeds"]) * 2
        result = verdict(got, chosen)
        (OUT / "verdict.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(json.dumps(result, indent=1))
