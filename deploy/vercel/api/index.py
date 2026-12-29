"""Online version of src/xids/api.py. Same addresses and answers, read from files built by deploy/export.py. Training is switched off."""
import csv
import io
import json
import re
import sys
from pathlib import Path
from typing import List

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from explain_copy import shapley  # noqa: E402
from features_copy import FEATURES, NAMES, features, perturb  # noqa: E402
from portable import DATA, bundle  # noqa: E402
from psi_copy import psi  # noqa: E402

app = FastAPI(title="QACS-IDS", description="CIC-IDS2017 and UNSW-NB15 research dashboard")
COLUMNS = ["duration_s", "fwd_packets", "bwd_packets", "fwd_bytes", "bwd_bytes", "is_udp"]
MAX_ROWS, MAX_BYTES = 40_000, 4_000_000
PAGES = {"datasets", "features", "models", "evaluate/cross-dataset", "robustness", "drift", "explanations", "experiments", "gaps", "reports"}


class Flow(BaseModel):
    duration_s: float = Field(ge=0, allow_inf_nan=False)
    fwd_packets: float = Field(ge=0, allow_inf_nan=False)
    bwd_packets: float = Field(ge=0, allow_inf_nan=False)
    fwd_bytes: float = Field(ge=0, allow_inf_nan=False)
    bwd_bytes: float = Field(ge=0, allow_inf_nan=False)
    is_udp: int = Field(ge=0, le=1)


class Choice(BaseModel):
    source: str = "cic"
    seed: int = 11
    model: str = "chosen_proposed"


class PredictRequest(Choice):
    flows: List[Flow] = Field(min_length=1, max_length=MAX_ROWS)


class ExplainRequest(Choice):
    flow: Flow


def detector(c):
    if c.source not in ("cic", "unsw") or c.seed not in (11, 22, 42):
        raise HTTPException(404, "Use source ['cic', 'unsw'] and seed [11, 22, 42]")
    models, chosen, background, reference = bundle(c.source, c.seed)
    name = {"chosen_proposed": chosen["proposed"], "chosen_baseline": chosen["baseline"]}.get(c.model, c.model)
    if name not in models:
        raise HTTPException(404, f"Unknown model. Use one of {sorted(models)}")
    return name, models[name], background, reference


def input_change(reference, window):
    """As in src/xids/drift.py."""
    p, j, k = [], [], []
    for a, b in zip(reference.T, window.T):
        edges = np.unique(np.quantile(a, np.linspace(0, 1, 11)))
        edges = np.r_[-np.inf, edges[1:-1], np.inf] if len(edges) > 2 else np.array([-np.inf, a.mean(), np.inf])
        p.append(psi(a, b))
        j.append(jensenshannon(np.histogram(a, edges)[0] + 1e-9, np.histogram(b, edges)[0] + 1e-9))
        k.append(ks_2samp(a, b).statistic)
    return dict(psi=float(np.mean(p)), js=float(np.mean(j)), ks=float(np.mean(k)))


def predict(p, choice):
    if ((p[:, 1] + p[:, 2]) <= 0).any():
        raise HTTPException(422, "Each flow needs at least one packet")
    name, d, _, reference = detector(choice)
    x = features(p)
    prob = d.probability(x)
    attack = prob >= d.threshold
    out = dict(model=name, source=choice.source, seed=choice.seed, threshold=d.threshold, flows=len(p), alerts=int(attack.sum()),
               results=[dict(label="Attack" if a else "Normal", probability=float(v), confidence=float(v if a else 1 - v)) for a, v in zip(attack, prob)])
    if len(p) >= 200:
        out["input_change"] = input_change(reference, x)
    return out


def values(flows):
    return np.array([[getattr(f, c) for c in COLUMNS] for f in flows], dtype=float)


@app.post("/api/train")
@app.get("/api/train/{job}")
def train(job: str = ""):
    raise HTTPException(403, "Training is switched off online. Run the project on your own computer to train.")


@app.post("/api/predict")
def predict_json(r: PredictRequest):
    return predict(values(r.flows), r)


@app.post("/api/predict/csv")
async def predict_csv(request: Request, source: str = "cic", seed: int = 11, model: str = "chosen_proposed"):
    body = await request.body()
    if len(body) > MAX_BYTES:
        raise HTTPException(413, "File is larger than 4 MB")
    try:
        rows = csv.DictReader(io.StringIO(body.decode("utf-8-sig")))
        v = np.array([[float(r[c]) for c in COLUMNS] for r in rows], dtype=float).reshape(-1, len(COLUMNS))
    except (ValueError, KeyError, TypeError, csv.Error) as e:
        raise HTTPException(422, f"The CSV needs numeric columns {COLUMNS}") from e
    if not 0 < len(v) <= MAX_ROWS:
        raise HTTPException(422, f"Send 1 to {MAX_ROWS} flows")
    if not np.isfinite(v).all() or (v < 0).any() or not np.isin(v[:, 5], [0, 1]).all():
        raise HTTPException(422, "Values must be finite and not negative; is_udp must be 0 or 1")
    return predict(v, Choice(source=source, seed=seed, model=model))


@app.get("/api/examples")
def examples(dataset: str = "cic", n: int = 20):
    """Random picks from 400 saved test flows with their true labels, half attack and half normal."""
    if dataset not in ("cic", "unsw"):
        raise HTTPException(404, "Use dataset cic or unsw")
    d, rng, half = np.load(DATA / f"examples_{dataset}.npz"), np.random.default_rng(), min(max(n, 2), 200) // 2
    rows = np.concatenate([rng.choice(np.flatnonzero(d["y"] == k), half, replace=False) for k in (1, 0)])
    return [dict(zip(COLUMNS, f), truth="Attack" if y else "Normal") for f, y in zip(d["flows"][rows].tolist(), d["y"][rows])]


@app.post("/api/explain")
def explain(r: ExplainRequest):
    name, d, background, _ = detector(r)
    p = values([r.flow])
    if p[0, 1] + p[0, 2] <= 0:
        raise HTTPException(422, "A flow needs at least one packet")
    x = features(p)
    phi, base = shapley(d.margin, x, background, 100, 0)
    changed = perturb(np.repeat(p, 50, axis=0), json.loads((DATA / "mild.json").read_text()), np.random.default_rng(0))
    label = int(d.predict(x)[0])
    return dict(model=name, label="Attack" if label else "Normal", probability=float(d.probability(x)[0]), base=float(base), margin=float(d.margin(x)[0]),
                contributions=[dict(feature=NAMES[i], meaning=FEATURES[NAMES[i]], value=float(x[0, i]), shap=float(phi[0, i])) for i in np.argsort(-np.abs(phi[0]))],
                same_decision_under_small_changes=float((d.predict(features(changed)) == label).mean()))


@app.get("/api/reports/{name}")
def report(name: str):
    if not re.fullmatch(r"[a-z_]+\.csv", name) or not (DATA / "reports" / name).exists():
        raise HTTPException(404, "Unknown report")
    return FileResponse(DATA / "reports" / name, media_type="text/csv", filename=name)


@app.get("/api/{page:path}")
def saved(page: str):
    if page not in PAGES:
        raise HTTPException(404, "Unknown address")
    return Response((DATA / (page.replace("/", "_") + ".json")).read_bytes(), media_type="application/json")
