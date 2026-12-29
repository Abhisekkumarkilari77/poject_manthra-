"""Run the exported study models with numpy only. Same steps and number types as scikit-learn, LightGBM, XGBoost and PyTorch."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import norm

DATA = Path(__file__).resolve().parents[1] / "data"


class Model:
    def __init__(self, a):
        self.a, self.kind, self.threshold = a, str(a["kind"]), float(a["cut"])

    def _trees(self, x, dtype):
        a, total, row = self.a, np.zeros(len(x), dtype), np.arange(len(x))
        feature, threshold, left, right, value = (a[k] for k in ("feature", "threshold", "left", "right", "value"))
        for root in a["roots"]:
            at = np.full(len(x), root, np.int32)
            while True:
                new = np.where(x[row, feature[at]] <= threshold[at], left[at], right[at])
                if (new == at).all():
                    break
                at = new
            total += value[at].astype(dtype)
        return total

    def _net(self, x):
        a, z = self.a, np.array(x, np.float32)
        for i in range(z.shape[1]):
            q, ref, c = a["quantiles"][:, i], a["references"], z[:, i].copy()
            low, high = c - 1e-7 < q[0], c + 1e-7 > q[-1]
            c[:] = 0.5 * (np.interp(c, q, ref) - np.interp(-c, -q[::-1], -ref[::-1]))
            c[high], c[low] = 1, 0
            edge = norm.ppf(1e-7 - np.spacing(1)), norm.ppf(1 - (1e-7 - np.spacing(1)))
            z[:, i] = np.clip(norm.ppf(c), *edge)
        z = np.clip(z, -3, 3)
        for i in (0, 2, 4):
            z = z @ a[f"w{i}"].T + a[f"w{i + 1}"]
            if i < 4:
                z = z * expit(z)
        return z[:, 0].astype(float)

    def margin(self, x):
        x, a = np.asarray(x, np.float32), self.a
        if self.kind == "JointNet":
            return self._net(x)
        if self.kind == "Pipeline":
            z = (x - a["mean"].astype(np.float32)) / a["scale"].astype(np.float32)
            p = expit(z @ a["coef"] + a["intercept"][0])
        elif self.kind == "XGBClassifier":
            p = 1 / (1 + np.exp(-(self._trees(x, np.float32) + a["base"][0])))
        elif self.kind == "LGBMClassifier":
            p = expit(self._trees(x, float))
        else:
            p = self._trees(x, float) / len(a["roots"])
        p = np.clip(p.astype(float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    def probability(self, x):
        k, b = self.a["platt"]
        return expit(self.margin(x) * k + b)

    def predict(self, x):
        return (self.probability(x) >= self.threshold).astype(int)


@lru_cache(maxsize=2)
def bundle(source, seed):
    path = DATA / f"{source}_{seed}"
    flat = np.load(path.with_suffix(".npz"))
    parts = {}
    for k in flat.files:
        if "/" in k:
            n, a = k.split("/")
            parts.setdefault(n, {})[a] = flat[k]
    return {n: Model(a) for n, a in parts.items()}, json.loads(path.with_suffix(".json").read_text()), flat["background"], flat["reference"]
