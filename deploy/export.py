"""Build the online dashboard in deploy/vercel from the study's own files. Run from the project folder: python deploy/export.py

Vercel cannot hold PyTorch, XGBoost, LightGBM and scikit-learn, so each trained model is written as plain arrays that numpy can read.
Nothing is trained and no study file is changed. deploy/check.py compares the answers with the original dashboard.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from client import Client  # noqa: E402

from src.xids import api, data  # noqa: E402

OUT = ROOT / "deploy/vercel"
PAGES = ["datasets", "features", "models", "evaluate/cross-dataset", "robustness", "drift", "explanations", "experiments", "gaps", "reports"]
SKIP = ("without_",)  # used by the feature study only, not offered on the page
EXAMPLES = 200        # per class and dataset


def floor32(t):
    """Largest float32 not above t, so that x <= t gives the same answer for every float32 x."""
    t = np.asarray(t, float)
    f = t.astype(np.float32)
    return np.where(f.astype(float) > t, np.nextafter(f, np.float32(-np.inf)), f).astype(np.float32)


def join(trees, columns=None):
    """trees: (feature, threshold, left, right, value) per tree, feature -1 marks a leaf. Children count within the tree."""
    roots, parts, start = [], [], 0
    for f, t, l, r, v in trees:
        n, f = len(f), np.asarray(f, np.int64)
        leaf, own = f < 0, np.arange(n)
        if columns is not None:
            f = np.where(leaf, 0, np.asarray(columns)[np.maximum(f, 0)])
        parts.append((np.where(leaf, 0, f).astype(np.uint8), np.where(leaf, np.inf, t).astype(np.float32),
                      (np.where(leaf, own, l) + start).astype(np.int32), (np.where(leaf, own, r) + start).astype(np.int32), np.asarray(v, float)))
        roots.append(start)
        start += n
    names = ("feature", "threshold", "left", "right", "value")
    return dict(roots=np.array(roots, np.int32), **{k: np.concatenate([p[i] for p in parts]) for i, k in enumerate(names)})


def sklearn_trees(forest):
    out = []
    for e in forest:
        t = e.tree_
        v = t.value[:, 0, :]
        out.append((np.where(t.children_left < 0, -1, t.feature), floor32(t.threshold), t.children_left, t.children_right, v[:, 1]))  # already shares of the leaf
    return out


def lightgbm_trees(model):
    out = []
    for info in model.booster_.dump_model()["tree_info"]:
        rows = []

        def walk(node):
            i = len(rows)
            rows.append(None)
            if "leaf_value" in node:
                rows[i] = (-1, 0, 0, 0, node["leaf_value"])
            else:
                assert node["decision_type"] == "<="
                rows[i] = (node["split_feature"], float(floor32(node["threshold"])), walk(node["left_child"]), walk(node["right_child"]), 0.0)
            return i
        walk(info["tree_structure"])
        out.append(tuple(map(np.array, zip(*rows))))
    return out


def xgboost_trees(model):
    raw = json.loads(bytes(model.get_booster().save_raw("json")))["learner"]
    out = []
    for t in raw["gradient_booster"]["model"]["trees"]:
        left, cond = np.array(t["left_children"]), np.array(t["split_conditions"], np.float32)
        out.append((np.where(left < 0, -1, t["split_indices"]), np.nextafter(cond, np.float32(-np.inf)), left, np.array(t["right_children"]), cond))
    return out


def arrays(d):
    m, kind = d.model, type(d.model).__name__
    if kind == "JointNet":
        s, w = m.scaler, [p.detach().numpy() for p in m.net.parameters()]
        a = dict(quantiles=s.quantiles_, references=s.references_, **{f"w{i}": v for i, v in enumerate(w)})
    elif kind == "Pipeline":
        s, l = m.steps[0][1], m.steps[1][1]
        a = dict(mean=s.mean_, scale=s.scale_, coef=l.coef_[0], intercept=l.intercept_)
    elif kind == "DecisionTreeClassifier":
        a = join(sklearn_trees([m]))
    elif kind == "RandomForestClassifier":
        a = join(sklearn_trees(m.estimators_))
    elif kind == "LGBMClassifier":
        a = join(lightgbm_trees(m))
    elif kind == "XGBClassifier":
        a = join(xgboost_trees(m))
        x = np.zeros((1, 13), np.float32)
        total = np.float32(0)
        for i in a["roots"]:
            while a["left"][i] != i:
                i = a["left"][i] if x[0, a["feature"][i]] <= a["threshold"][i] else a["right"][i]
            total += np.float32(a["value"][i])
        a["base"] = np.array([m.predict(x, output_margin=True)[0] - total], np.float32)
    else:
        raise TypeError(kind)
    return dict(kind=np.array(kind), platt=np.array([d.platt.coef_[0, 0], d.platt.intercept_[0]]), cut=np.array(d.threshold), **a)


def main():
    store = OUT / "data"
    shutil.rmtree(store, ignore_errors=True)
    (store / "reports").mkdir(parents=True)
    client = Client(api.app)
    for p in PAGES:
        r = client.get("/api/" + p)
        r.raise_for_status()
        (store / (p.replace("/", "_") + ".json")).write_text(json.dumps(r.json(), separators=(",", ":")), encoding="utf-8")
    for p in api.SUMMARY.glob("*.csv"):
        shutil.copy(p, store / "reports" / p.name)
    cfg = data.config()
    for s in cfg["datasets"]:
        for k in cfg["seeds"]:
            models, chosen = api.bundle(s, k)
            flat = {f"{n}/{a}": v for n, d in models.items() if not n.startswith(SKIP) for a, v in arrays(d).items()}
            x = api.reference(s, k)
            # background: 200 rows for explanations. reference: each column sorted on its own, enough for the change measures.
            np.savez_compressed(store / f"{s}_{k}.npz", background=x[:200], reference=np.sort(x, axis=0), **flat)
            (store / f"{s}_{k}.json").write_text(json.dumps(chosen))
        test, y = data.partitions(s, 11)["test"], np.load(data.POOL / f"{s}_y.npy")
        rng = np.random.default_rng(0)
        rows = np.concatenate([rng.choice(test[y[test] == c], EXAMPLES, replace=False) for c in (1, 0)])
        np.savez_compressed(store / f"examples_{s}.npz", flows=data.flows(s)[rows], y=y[rows])
    (store / "mild.json").write_text(json.dumps(cfg["adversarial"]["strengths"]["mild"]))
    for a, b in (("src/xids/features.py", "features_copy.py"), ("src/xids/explain.py", "explain_copy.py"), ("src/monitoring/population_drift.py", "psi_copy.py")):
        shutil.copy(ROOT / a, OUT / "lib" / b)
    page = (ROOT / "src/xids/dashboard.html").read_text(encoding="utf-8")
    for a, b in (("Files stay on this computer.", "Files are sent to the server, classified and not saved. Online limit: 4 MB and 40,000 flows."),
                 ("Training uses one dataset only. A new run is saved separately and never replaces the locked study models.",
                  "Training uses one dataset only. New runs are switched off online; run the project on your own computer to train."),
                 ('<button id="go">Start training</button>', '<button id="go" disabled>Start training</button>')):
        assert page.count(a) == 1, a
        page = page.replace(a, b)
    (OUT / "public/index.html").write_text(page, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
