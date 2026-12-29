"""Runs the locked reach.py unchanged, except that a run whose labelled flows hold one class only does not crash.

Written after the lock, because 5G-NIDD seed 22 drew 40,000 labelled flows without an attack. Such a run gives every flow the same
score, so its recall at 5% false alarms is 0. The locked split, seeds, mean and stop rule stay. usage: as reach.py one NETWORK
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE / "code"))
import reach  # noqa: E402

original = reach.models


class Safe:
    def __init__(self, model):
        self.model, self.constant = model, False

    def fit(self, x, y):
        self.constant = len(np.unique(y)) < 2
        if not self.constant:
            self.model.fit(x, y)
        return self

    def predict_proba(self, x):
        return np.full((len(x), 2), 0.5) if self.constant else self.model.predict_proba(x)


reach.models = lambda seed: {k: Safe(m) for k, m in original(seed).items()}

if __name__ == "__main__":
    for k, v in json.loads((HERE / "results/lock.json").read_text()).items():
        assert hashlib.sha256((HERE / k).read_bytes()).hexdigest() == v, f"{k} was changed after the lock"
    reach.one(sys.argv[1], json.loads((HERE / "settings.json").read_text(encoding="utf-8"))["step2"])
