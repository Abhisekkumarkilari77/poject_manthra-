"""Backend for the two-dataset IDS dashboard. Run: python -m src.xids.api  (serves this computer only)."""
from __future__ import annotations

import io
import json
import re
import subprocess
import sys
import uuid
import warnings
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.xids import data
from src.xids.drift import input_change
from src.xids.explain import shapley
from src.xids.features import FEATURES, NAMES, features, perturb

warnings.filterwarnings("ignore")
app = FastAPI(title="QACS-IDS", description="CIC-IDS2017 and UNSW-NB15 research dashboard")
SUMMARY, JOBS, PAGE = data.OUT / "summary", data.OUT / "jobs", Path(__file__).with_name("dashboard.html")
MAX_ROWS, MAX_BYTES = 50_000, 10_000_000
RUNNING: dict[str, subprocess.Popen] = {}


class Flow(BaseModel):
    duration_s: float = Field(ge=0, allow_inf_nan=False)
    fwd_packets: float = Field(ge=0, allow_inf_nan=False)
    bwd_packets: float = Field(ge=0, allow_inf_nan=False)
    fwd_bytes: float = Field(ge=0, allow_inf_nan=False, description="IP bytes")
    bwd_bytes: float = Field(ge=0, allow_inf_nan=False, description="IP bytes")
    is_udp: int = Field(ge=0, le=1)


class Choice(BaseModel):
    source: str = "cic"
    seed: int = 11
    model: str = "chosen_proposed"


class PredictRequest(Choice):
    flows: list[Flow] = Field(min_length=1, max_length=MAX_ROWS)


class ExplainRequest(Choice):
    flow: Flow


class TrainRequest(BaseModel):
    source: str
    seed: int


def check(source: str, seed: int):
    cfg = data.config()
    if source not in cfg["datasets"] or seed not in cfg["seeds"]:
        raise HTTPException(404, f"Use source {cfg['datasets']} and seed {cfg['seeds']}")


@lru_cache(maxsize=2)
def bundle(source: str, seed: int):
    path = data.OUT / f"models/{source}_{seed}"
    if not path.with_suffix(".joblib").exists():
        raise HTTPException(503, "Models are not trained yet")
    return joblib.load(path.with_suffix(".joblib")), json.loads(path.with_suffix(".json").read_text())


@lru_cache(maxsize=2)
def reference(source: str, seed: int):
    """Training flows of the model: background for explanations and reference for input change."""
    rows = np.random.default_rng(seed).choice(data.partitions(source, seed)["train"], 5000, replace=False)
    return features(data.flows(source)[rows])


def detector(c: Choice):
    check(c.source, c.seed)
    models, chosen = bundle(c.source, c.seed)
    name = {"chosen_proposed": chosen["proposed"], "chosen_baseline": chosen["baseline"]}.get(c.model, c.model)
    if name not in models:
        raise HTTPException(404, f"Unknown model. Use one of {sorted(models)}")
    return name, models[name]


def records(path: Path):
    if not path.exists():
        raise HTTPException(503, f"{path.name} has not been produced yet")
    return json.loads(pd.read_csv(path).to_json(orient="records"))


def predict(p: np.ndarray, choice: Choice) -> dict:
    if ((p[:, 1] + p[:, 2]) <= 0).any():
        raise HTTPException(422, "Each flow needs at least one packet")
    name, d = detector(choice)
    x = features(p)
    prob = d.probability(x)
    attack = prob >= d.threshold
    out = dict(model=name, source=choice.source, seed=choice.seed, threshold=d.threshold, flows=len(p), alerts=int(attack.sum()),
               results=[dict(label="Attack" if a else "Normal", probability=float(v), confidence=float(v if a else 1 - v))
                        for a, v in zip(attack, prob)])
    if len(p) >= 200:
        out["input_change"] = input_change(reference(choice.source, choice.seed), x)
    return out


@app.get("/", include_in_schema=False)
def page():
    return FileResponse(PAGE)


@app.get("/api/datasets")
def datasets():
    return [json.loads((data.POOL / f"{n}_audit.json").read_text()) for n in data.config()["datasets"]]


@app.get("/api/features")
def feature_contract():
    return dict(contract=json.loads((data.ROOT / "COMMON_FEATURE_CONTRACT.json").read_text()), shift=records(SUMMARY / "feature_shift.csv"))


@app.get("/api/models")
def models():
    out = []
    for s in data.config()["datasets"]:
        for k in data.config()["seeds"]:
            path = data.OUT / f"models/{s}_{k}"
            chosen = json.loads(path.with_suffix(".json").read_text())
            out += [{**r, "chosen": r["model"] in chosen.values()} for r in records(Path(f"{path}_selection.csv"))]
    return out


@app.post("/api/train", status_code=202)
def train(r: TrainRequest):
    """Retrain in a separate folder. The locked study models are never replaced."""
    check(r.source, r.seed)
    if any(p.poll() is None for p in RUNNING.values()):
        raise HTTPException(409, "A training job is already running")
    job = uuid.uuid4().hex[:12]
    folder = JOBS / job
    folder.mkdir(parents=True)
    code = ("import sys,pathlib;sys.path.insert(0,'scripts');import run_xids as r;"
            "r.MODELS=pathlib.Path(sys.argv[1]);r.train(sys.argv[2],int(sys.argv[3]))")
    with (folder / "log.txt").open("w") as log:
        RUNNING[job] = subprocess.Popen([sys.executable, "-c", code, str(folder), r.source, str(r.seed)], cwd=data.ROOT, stdout=log, stderr=log)
    return dict(job=job, status="running")


@app.get("/api/train/{job}")
def train_status(job: str):
    if job not in RUNNING:
        raise HTTPException(404, "Unknown job")
    code = RUNNING[job].poll()
    status = "running" if code is None else "finished" if code == 0 else "failed"
    selection = list((JOBS / job).glob("*_selection.csv"))
    return dict(job=job, status=status, log=(JOBS / job / "log.txt").read_text()[-3000:],
                results=records(selection[0]) if status == "finished" else None)


@app.post("/api/predict")
def predict_json(r: PredictRequest):
    return predict(np.array([[getattr(f, c) for c in data.PRIMITIVES] for f in r.flows], dtype=float), r)


@app.post("/api/predict/csv")
async def predict_csv(request: Request, source: str = "cic", seed: int = 11, model: str = "chosen_proposed"):
    body = b""
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_BYTES:
            raise HTTPException(413, "File is larger than 10 MB")
    try:
        d = pd.read_csv(io.BytesIO(body))
        values = d[data.PRIMITIVES].apply(pd.to_numeric, errors="raise").to_numpy(float)
    except (ValueError, KeyError) as e:
        raise HTTPException(422, f"The CSV needs numeric columns {data.PRIMITIVES}") from e
    if not 0 < len(values) <= MAX_ROWS:
        raise HTTPException(422, f"Send 1 to {MAX_ROWS} flows")
    if not np.isfinite(values).all() or (values < 0).any() or not np.isin(values[:, 5], [0, 1]).all():
        raise HTTPException(422, "Values must be finite and not negative; is_udp must be 0 or 1")
    return predict(values, Choice(source=source, seed=seed, model=model))


@app.get("/api/examples")
def examples(dataset: str = "cic", n: int = 20):
    """Random test flows with their true labels, half attack and half normal."""
    check(dataset, 11)
    test, y = data.partitions(dataset, 11)["test"], np.load(data.POOL / f"{dataset}_y.npy")
    rng, half = np.random.default_rng(), min(max(n, 2), 200) // 2
    rows = np.concatenate([rng.choice(test[y[test] == k], half, replace=False) for k in (1, 0)])
    d = pd.DataFrame(data.flows(dataset)[rows], columns=data.PRIMITIVES)
    d["truth"] = np.where(y[rows] == 1, "Attack", "Normal")
    return json.loads(d.to_json(orient="records"))


@app.post("/api/explain")
def explain(r: ExplainRequest):
    name, d = detector(r)
    p = np.array([[getattr(r.flow, c) for c in data.PRIMITIVES]], dtype=float)
    if p[0, 1] + p[0, 2] <= 0:
        raise HTTPException(422, "A flow needs at least one packet")
    background = reference(r.source, r.seed)[:200]
    phi, base = shapley(d.margin, features(p), background, 100, 0)
    strength = data.config()["adversarial"]["strengths"]["mild"]
    changed = perturb(np.repeat(p, 50, axis=0), strength, np.random.default_rng(0))
    label = int(d.predict(features(p))[0])
    order = np.argsort(-np.abs(phi[0]))
    return dict(model=name, label="Attack" if label else "Normal", probability=float(d.probability(features(p))[0]), base=base,
                margin=float(d.margin(features(p))[0]),
                contributions=[dict(feature=NAMES[i], meaning=FEATURES[NAMES[i]], value=float(features(p)[0, i]), shap=float(phi[0, i])) for i in order],
                same_decision_under_small_changes=float((d.predict(features(changed)) == label).mean()))


@app.get("/api/evaluate/cross-dataset")
def cross_dataset():
    return dict(results=records(SUMMARY / "transfer.csv"), comparisons=records(SUMMARY / "comparisons.csv"))


@app.get("/api/robustness")
def robustness():
    return records(SUMMARY / "robustness.csv")


@app.get("/api/drift")
def drift():
    return dict(windows=records(SUMMARY / "drift_windows.csv"), strategies=records(SUMMARY / "drift_strategies.csv"),
                performance=records(SUMMARY / "drift_performance.csv"))


@app.get("/api/explanations")
def explanations():
    return dict(reliability=records(SUMMARY / "explanation.csv"), importance=records(SUMMARY / "importance.csv"))


@app.get("/api/experiments")
def experiments():
    return dict(protocol=data.config(), ablation=records(SUMMARY / "ablation.csv"), objectives=records(SUMMARY / "objectives.csv"))


@app.get("/api/gaps")
def gaps():
    """Status of the eleven research gaps and the tables behind the five added ones."""
    parts = ("fusion", "abstention", "measurement", "cost", "near_copies")
    return dict(status=records(SUMMARY / "gaps.csv"), **{k: records(SUMMARY / f"gap_{k}.csv") for k in parts})


@app.get("/api/reports")
def reports():
    return sorted(p.name for p in SUMMARY.glob("*.csv"))


@app.get("/api/reports/{name}")
def report(name: str):
    if not re.fullmatch(r"[a-z_]+\.csv", name) or not (SUMMARY / name).exists():
        raise HTTPException(404, "Unknown report")
    return FileResponse(SUMMARY / name, media_type="text/csv", filename=name)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8017)
