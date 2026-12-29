"""Compare the online version with the original dashboard. Argument: cic or unsw."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from client import Client  # noqa: E402

from src.xids import api, data  # noqa: E402
from src.xids.features import features  # noqa: E402

spec = importlib.util.spec_from_file_location("online", ROOT / "deploy/vercel/api/index.py")
online = importlib.util.module_from_spec(spec)
spec.loader.exec_module(online)
a, b, s = Client(api.app), Client(online.app), sys.argv[1]

for p in online.PAGES:
    assert a.get("/api/" + p).json() == b.get("/api/" + p).json(), p
for n in a.get("/api/reports").json():
    assert a.get("/api/reports/" + n).content == b.get("/api/reports/" + n).content, n
rng = np.random.default_rng(1)
other = {"cic": "unsw", "unsw": "cic"}[s]
flows = np.concatenate([data.flows(n)[rng.choice(len(np.load(data.POOL / f"{n}_y.npy")), 5000, replace=False)] for n in (s, other)])
x, worst, changed = features(flows), 0.0, 0
for k in data.config()["seeds"]:
    old, new = api.bundle(s, k)[0], online.bundle(s, k)[0]
    for n, m in new.items():
        gap = float(np.abs(old[n].probability(x) - m.probability(x)).max())
        flips = int((old[n].predict(x) != m.predict(x)).sum())
        worst, changed = max(worst, gap), changed + flips
        if gap > 1e-4 or flips:
            print("  differs:", s, k, n, "largest probability gap", gap, "changed decisions", flips)
    c = [dict(zip(data.PRIMITIVES, map(float, f))) for f in flows[rng.choice(len(flows), 300)]]
    for f in c:
        f["is_udp"] = int(f["is_udp"])
    r = dict(source=s, seed=k, flows=c)
    p, q = (t.post("/api/predict", json=r).json() for t in (a, b))
    assert p["alerts"] == q["alerts"] and all(abs(p["input_change"][i] - q["input_change"][i]) < 1e-6 for i in p["input_change"]), (p["input_change"], q["input_change"])
    text = ",".join(data.PRIMITIVES) + "\n" + "\n".join(",".join(str(f[i]) for i in data.PRIMITIVES) for f in c)
    assert b.post(f"/api/predict/csv?source={s}&seed={k}", content=text).json() == q
    for m in ("chosen_proposed", "chosen_baseline"):
        p, q = (t.post("/api/explain", json=dict(source=s, seed=k, model=m, flow=c[0])).json() for t in (a, b))
        u, v = ({i["feature"]: i["shap"] for i in t["contributions"]} for t in (p, q))
        assert p["label"] == q["label"] and p["same_decision_under_small_changes"] == q["same_decision_under_small_changes"] and max(abs(u[i] - v[i]) for i in u) < 1e-2, (p, q)
bad = [b.post("/api/train", json=dict(source="cic", seed=11)).status_code, b.post("/api/predict/csv", content="x,y\n1,2").status_code, b.get("/api/zzz").status_code,
       b.get("/api/examples?dataset=zzz").status_code, b.get("/api/reports/..%2Fmild.json").status_code]
e = b.get(f"/api/examples?n=20&dataset={s}").json()
assert bad == [403, 422, 404, 404, 404] and [i["truth"] for i in e].count("Attack") == 10 and len(e) == 20, bad
print(s, "OK: 3 seeds,", len(new), "models each,", len(flows), "flows; largest probability gap", worst, "; changed decisions", changed)
