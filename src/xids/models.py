"""Baselines (Phase 4) and the jointly optimised network (Phases 6 and 10). All fitting is source-only."""
from __future__ import annotations

import numpy as np
import torch
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, f1_score, precision_score,
                             roc_auc_score, roc_curve)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.xids.features import features, perturb

LABELS = {"logistic_regression": "Logistic Regression", "decision_tree": "Decision Tree", "random_forest": "Random Forest",
          "xgboost": "XGBoost", "lightgbm": "LightGBM"}


def baseline(name: str, setting: dict, seed: int, ratio: float = 1.0):
    """ratio = normal / attack rows, used where class_weight does not exist."""
    if name == "logistic_regression":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced", **setting))
    if name == "decision_tree":
        return DecisionTreeClassifier(min_samples_leaf=5, class_weight="balanced", random_state=seed, **setting)
    if name == "random_forest":
        return RandomForestClassifier(100, min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=2, random_state=seed, **setting)
    if name == "xgboost":
        return XGBClassifier(n_estimators=200, learning_rate=0.1, subsample=0.8, tree_method="hist", scale_pos_weight=ratio,
                             n_jobs=2, random_state=seed, **setting)
    if name == "lightgbm":
        return LGBMClassifier(n_estimators=200, learning_rate=0.1, class_weight="balanced", n_jobs=2, random_state=seed,
                              deterministic=True, force_col_wise=True, verbose=-1, **setting)
    raise ValueError(name)


class JointNet:
    """Small network trained on classification + generalization + robustness + explanation losses.

    generalization: variance of the risk across source environments (V-REx style)
    robustness:     loss on randomly changed but valid copies of the same flows
    explanation:    1 - cosine similarity of gradient x input between a flow and its changed copy
    """

    def __init__(self, cfg: dict, weights, seed: int, strength: float = 5.0):
        self.cfg, self.weights, self.seed, self.strength = cfg, tuple(weights), seed, strength
        self.scaler = QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=seed)

    def _scale(self, x):
        return torch.from_numpy(np.clip(self.scaler.transform(x), -3, 3).astype(np.float32))

    def fit(self, primitives, y, environment):
        a, b, c = self.weights
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        clean = features(primitives)
        self.scaler.fit(clean)
        x = self._scale(clean)
        copies = [self._scale(features(perturb(primitives, self.strength, rng))) for _ in range(3)] if b or c else None
        y = torch.from_numpy(np.asarray(y, dtype=np.float32))
        environment = torch.from_numpy(np.asarray(environment))
        weight = torch.where(y == 1, len(y) / (2 * y.sum()), len(y) / (2 * (1 - y).sum()))
        h = self.cfg["hidden"]
        self.net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], h), torch.nn.SiLU(), torch.nn.Linear(h, h), torch.nn.SiLU(),
                                       torch.nn.Linear(h, 1))
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.cfg["learning_rate"], weight_decay=self.cfg["weight_decay"])
        bce = torch.nn.functional.binary_cross_entropy_with_logits
        for epoch in range(self.cfg["epochs"]):
            for batch in torch.from_numpy(rng.permutation(len(y))).split(self.cfg["batch"]):
                xb, yb = x[batch].requires_grad_(bool(c)), y[batch]
                out = self.net(xb)[:, 0]
                each = bce(out, yb, reduction="none") * weight[batch]
                loss = each.mean()
                if a:
                    risks = [each[environment[batch] == e].mean() for e in environment.unique() if (environment[batch] == e).any()]
                    loss = loss + a * torch.stack(risks).var(unbiased=False)
                if b or c:
                    xp = copies[epoch % 3][batch].requires_grad_(bool(c))
                    changed = self.net(xp)[:, 0]
                    if b:
                        loss = loss + b * (bce(changed, yb, reduction="none") * weight[batch]).mean()
                    if c:
                        g = torch.autograd.grad(out.sum(), xb, create_graph=True)[0] * xb
                        gp = torch.autograd.grad(changed.sum(), xp, create_graph=True)[0] * xp
                        loss = loss + c * (1 - torch.nn.functional.cosine_similarity(g, gp, dim=1)).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        return self

    def margin(self, x, scaler=None):
        x = self._scale(x) if scaler is None else torch.from_numpy(np.clip(scaler.transform(x), -3, 3).astype(np.float32))
        with torch.no_grad():
            return self.net(x)[:, 0].double().numpy()


class Subset:
    """A model that sees only some columns."""

    def __init__(self, model, columns):
        self.model, self.columns = model, columns

    def predict_proba(self, x):
        return self.model.predict_proba(np.asarray(x)[:, self.columns])


class Detector:
    """A fitted model with Platt calibration and a decision threshold, both from source validation data."""

    def __init__(self, name, model):
        self.name, self.model = name, model

    def margin(self, x, scaler=None):
        if isinstance(self.model, JointNet):
            return self.model.margin(x, scaler)
        p = np.clip(self.model.predict_proba(x)[:, 1].astype(float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    def calibrate(self, x, y, seed):
        half = np.random.default_rng(seed).random(len(y)) < 0.5
        m = self.margin(x)
        self.platt = LogisticRegression(C=1e6).fit(m[half, None], y[half])
        self.threshold = best_threshold(y[~half], self.platt.predict_proba(m[~half, None])[:, 1])
        return self

    def probability(self, x, scaler=None):
        return self.platt.predict_proba(self.margin(x, scaler)[:, None])[:, 1]

    def predict(self, x):
        return (self.probability(x) >= self.threshold).astype(int)


def best_threshold(y, p) -> float:
    """Threshold with the highest macro-F1."""
    y = np.asarray(y)
    fpr, tpr, t = roc_curve(y, p)
    pos, neg = (y == 1).sum(), (y == 0).sum()
    tp, fp = tpr * pos, fpr * neg
    f_attack = 2 * tp / (tp + fp + pos)
    f_normal = 2 * (neg - fp) / ((neg - fp) + (pos - tp) + neg)
    return float(min(t[np.argmax(f_attack + f_normal)], 1.0))


def metrics(y, p, threshold) -> dict:
    y, h = np.asarray(y), (np.asarray(p) >= threshold).astype(int)
    return dict(macro_f1=f1_score(y, h, average="macro"), attack_recall=float(h[y == 1].mean()), fpr=float(h[y == 0].mean()),
                accuracy=accuracy_score(y, h), precision=precision_score(y, h, zero_division=0),
                balanced_accuracy=balanced_accuracy_score(y, h), roc_auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p))
