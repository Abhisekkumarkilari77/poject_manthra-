import asyncio
import hashlib
import json

import httpx
import numpy as np
import pandas as pd
import pytest

from src.utils.leakage import LeakageError
from src.utils.label_vault import SealedLabels, assert_disjoint
from src.xids import data
from src.xids.drift import Adwin, input_change, relation_change
from src.xids.explain import rowwise, shapley
from src.xids.features import NAMES, features, noise, perturb, valid_change
from src.xids.models import Detector, JointNet, best_threshold

CFG = data.config()


def sample(n=400, seed=0):
    r = np.random.default_rng(seed)
    fp, bp = r.integers(1, 50, n), r.integers(0, 50, n)
    return np.column_stack([r.exponential(2, n), fp, bp, fp * r.integers(46, 1400, n), bp * r.integers(46, 1400, n), r.integers(0, 2, n)]).astype(float)


# dataset adapters
def test_only_two_datasets():
    assert CFG["datasets"] == ["cic", "unsw"]
    assert {d for pair in CFG["experiments"].values() for d in pair} == {"cic", "unsw"}


def test_cic_clock_and_labels():
    t = data.cic_time(pd.Series(["5/7/2017 8:42", "5/7/2017 2:43", "03/07/2017 12:10:05"]))
    assert list(t.dt.hour) == [8, 14, 12] and (t.dt.month == 7).all()
    assert data.cic_family("DDoS") == "DDoS" and data.cic_family("DoS Hulk") == "DoS" and data.cic_family("BENIGN") == "Normal"
    with pytest.raises(ValueError):
        data.cic_family("mystery")


@pytest.mark.parametrize("name,rows,attacks", [("cic", 2830743, 557646), ("unsw", 2540047, 321283)])
def test_dataset_integrity(name, rows, attacks):
    audit = json.loads((data.POOL / f"{name}_audit.json").read_text())
    assert (audit["rows"], audit["attacks"]) == (rows, attacks)
    d, y = pd.read_parquet(data.POOL / f"{name}.parquet"), np.load(data.POOL / f"{name}_y.npy")
    assert len(d) == len(y) == audit["kept_rows"] and set(np.unique(y)) == {0, 1}
    assert "family" not in d and np.isfinite(d[data.PRIMITIVES].to_numpy()).all() and d.time.is_monotonic_increasing
    assert d.group.value_counts().max() <= CFG["population"]["maximum_flows_per_signature"]


@pytest.mark.parametrize("name", ["cic", "unsw"])
@pytest.mark.parametrize("seed", CFG["seeds"])
def test_no_leakage_between_partitions(name, seed):
    parts = data.partitions(name, seed)
    group = pd.read_parquet(data.POOL / f"{name}.parquet", columns=["group"]).group.to_numpy()
    assert_disjoint({k: group[v] for k, v in parts.items()})
    assert all(np.array_equal(v, data.partitions(name, seed)[k]) for k, v in parts.items())


def test_labels_stay_sealed_without_lock(tmp_path):
    with pytest.raises(LeakageError):
        SealedLabels(data.POOL / "cic_y.npy").open(tmp_path / "missing.json")


def test_locked_models_unchanged():
    for path, digest in json.loads((data.OUT / "lock.json").read_text())["outputs"].items():
        assert hashlib.sha256((data.ROOT / path).read_bytes()).hexdigest() == digest, path


# feature contract
def test_features_are_finite_and_consistent():
    p = np.vstack([sample(), [0, 1, 0, 46, 0, 0]])
    x = features(p)
    assert x.shape == (401, len(NAMES)) and np.isfinite(x).all()
    assert x[-1, NAMES.index("no_reply")] == 1 and x[-1, NAMES.index("fwd_packet_share")] == 1
    contract = json.loads((data.ROOT / "COMMON_FEATURE_CONTRACT.json").read_text())
    assert list(contract["features"]) == NAMES


@pytest.mark.parametrize("strength", CFG["adversarial"]["strengths"].values())
def test_changes_are_valid(strength):
    p, rng = sample(5000), np.random.default_rng(1)
    q = perturb(p, strength, rng)
    assert valid_change(p, q, strength).all() and (q != p).any()
    bad = q.copy()
    bad[:, 4] += 1
    assert not valid_change(p, bad, strength).any()
    assert np.array_equal(noise(p, .05, rng)[:, 1:], p[:, 1:])


# models
def test_network_learns_and_is_reproducible():
    p = sample(3000)
    y = (p[:, 1] > 25).astype(int)
    make = lambda: JointNet({**CFG["proposed"], "epochs": 6}, (1, 1, 0.2), 3).fit(p, y, np.arange(3000) % 3)
    a, b = make().margin(features(p)), make().margin(features(p))
    assert np.allclose(a, b, atol=1e-5)
    # Accuracy is judged on the plain loss: valid changes add packets, which is the quantity that defines this toy label.
    plain = JointNet({**CFG["proposed"], "epochs": 30}, (0, 0, 0), 3).fit(p, y, np.arange(3000) % 3)
    d = Detector("n", plain).calibrate(features(p), y, 0)
    assert (d.predict(features(p)) == y).mean() > .95


def test_best_threshold_matches_search():
    from sklearn.metrics import f1_score
    r = np.random.default_rng(0)
    y = r.integers(0, 2, 300)
    s = np.round(np.clip(y * .3 + r.random(300) * .7, 0, 1), 2)
    score = lambda t: f1_score(y, s >= t, average="macro")
    assert score(best_threshold(y, s)) == pytest.approx(max(map(score, np.unique(s))))


# drift
def test_drift_statistics():
    r = np.random.default_rng(0)
    a, b = r.normal(size=(4000, 3)), r.normal(size=(4000, 3))
    quiet, moved = input_change(a, b), input_change(a, b + 1)
    assert all(moved[k] > 3 * quiet[k] for k in quiet)
    y = (a[:, 0] > 0).astype(int)
    same, flipped = relation_change(a, y, b, (b[:, 0] > 0).astype(int))[0], relation_change(a, y, b, (b[:, 0] <= 0).astype(int))[0]
    assert same < .1 and flipped > .8  # labels changed although inputs did not


def test_adwin_reacts_to_error_change_only():
    r, steady, jump = np.random.default_rng(0), Adwin(), Adwin()
    assert not any(steady.update(r.random(2000) < .1) for _ in range(12))
    assert any(jump.update(r.random(2000) < (.1 if i < 6 else .4)) for i in range(12))


# explanations
def test_shapley_is_exact_for_linear_model():
    r = np.random.default_rng(0)
    w, x, background = np.array([1., -2, 0, 3]), r.normal(size=(20, 4)), r.normal(size=(50, 4))
    phi, base = shapley(lambda v: v @ w, x, background, 2000, 0)
    assert np.allclose(phi.sum(1) + base, x.astype(np.float32) @ w, atol=1e-4)
    assert np.allclose(phi, w * (x - background.mean(0)), atol=.35) and np.allclose(phi[:, 2], 0)
    assert rowwise(phi, phi) == pytest.approx(dict(cosine=1, spearman=1, top3_overlap=1))


# API
@pytest.fixture(scope="module")
def client():
    from src.xids.api import app

    class Client:
        """Direct calls into the app: starlette's TestClient does not accept the installed httpx version."""

        def request(self, method, path, **kw):
            async def call():
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
                    return await c.request(method, path, **kw)
            return asyncio.run(call())

        def get(self, path):
            return self.request("GET", path)

        def post(self, path, **kw):
            return self.request("POST", path, **kw)

    return Client()


FLOW = dict(duration_s=1.2, fwd_packets=6, bwd_packets=5, fwd_bytes=700, bwd_bytes=3000, is_udp=0)


@pytest.mark.parametrize("path", ["/", "/api/datasets", "/api/features", "/api/models", "/api/evaluate/cross-dataset", "/api/robustness", "/api/drift",
                                  "/api/explanations", "/api/experiments", "/api/reports", "/api/reports/transfer.csv", "/api/gaps", "/api/examples?dataset=unsw&n=4"])
def test_api_reads(client, path):
    r = client.get(path)
    assert r.status_code == 200 and r.content


def test_api_predict_and_explain(client):
    r = client.post("/api/predict", json=dict(flows=[FLOW] * 200, source="unsw", seed=22, model="lightgbm")).json()
    assert r["flows"] == 200 and 0 <= r["results"][0]["probability"] <= 1 and r["input_change"]["psi"] > 0
    csv = pd.DataFrame([FLOW] * 3).to_csv(index=False)
    same = client.post("/api/predict/csv?source=unsw&seed=22&model=lightgbm", content=csv).json()
    assert same["results"][0] == r["results"][0]
    e = client.post("/api/explain", json=dict(flow=FLOW)).json()
    assert sum(c["shap"] for c in e["contributions"]) + e["base"] == pytest.approx(e["margin"], abs=1e-3)


def test_api_rejects_bad_input(client):
    post = lambda body, path="/api/predict": client.post(path, json=body).status_code
    assert post(dict(flows=[{**FLOW, "duration_s": -1}])) == 422
    assert post(dict(flows=[{**FLOW, "fwd_packets": 0, "bwd_packets": 0}])) == 422
    assert post(dict(flows=[FLOW], source="ton")) == 404 and post(dict(flows=[FLOW], model="x")) == 404
    assert post(dict(source="ton", seed=11), "/api/train") == 404
    assert client.post("/api/predict/csv", content="a,b\n1,2").status_code == 422
    assert client.get("/api/reports/..%2f..%2fREADME.md").status_code == 404 and client.get("/api/train/none").status_code == 404
