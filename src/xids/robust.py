"""Joint network with adversarial training (G9) and controllable loss weighting (G11).

Same architecture and scaling as models.JointNet. With default options it reproduces JointNet exactly (tested).
"""
from __future__ import annotations

import numpy as np
import torch

from src.xids.features import features, perturb, sensor_error, valid_change
from src.xids.models import JointNet

PARTS = ("class", "generalization", "robustness", "explanation")


class TunedNet(JointNet):
    def __init__(self, cfg, weights, seed, strength=5.0, epochs=None, mode="fixed", search=0, attack_only=False, sensor_noise=False,
                 pairing=0.0, diagnose=False):
        cfg = {**cfg, "epochs": epochs or cfg["epochs"]}
        super().__init__(cfg, weights, seed, strength)
        self.mode, self.search, self.attack_only = mode, search, attack_only
        self.sensor_noise, self.pairing, self.diagnose = sensor_noise, pairing, diagnose

    def _adversarial(self, p, y, epoch, rng):
        """Hardest valid copy found by a guided search against the current network. Allowed size grows over the first half."""
        ramp = min(1.0, (epoch + 1) / max(1, self.cfg["epochs"] // 2))
        strength = 1.5 + (self.strength - 1.5) * ramp
        q = p.copy() if self.attack_only else perturb(p, strength, rng)
        rows = np.flatnonzero(y == 1)  # only attacks are searched: the sender wants to look normal
        origin = p[rows]
        best, score = origin.copy(), self.margin(features(origin))
        for k in range(self.search):
            candidate = perturb(best if k % 2 else origin, strength ** 0.3 if k % 2 else strength, rng)
            bad = ~valid_change(origin, candidate, strength)
            candidate[bad] = origin[bad]
            s = self.margin(features(candidate))
            better = s < score
            best[better], score[better] = candidate[better], s[better]
        q[rows] = best
        return q

    def _balance(self, parts, base, params):
        """Scale every extra loss so that its gradient norm matches the class loss times its base weight."""
        norm = {}
        for k, v in parts.items():
            g = torch.autograd.grad(v, params, retain_graph=True, allow_unused=True)
            norm[k] = float(torch.sqrt(sum((x ** 2).sum() for x in g if x is not None)))
        return {k: base[k] if k == "class" else base[k] * float(np.clip(norm["class"] / max(norm[k], 1e-8), 0.1, 10)) for k in parts}

    def _conflict(self, parts, params):
        flat = {}
        for k, v in parts.items():
            g = torch.autograd.grad(v, params, retain_graph=True, allow_unused=True)
            flat[k] = torch.cat([(x if x is not None else torch.zeros_like(p)).flatten() for x, p in zip(g, params)])
        c = flat.pop("class")
        return {f"cos_{k}": float(torch.nn.functional.cosine_similarity(c, v, dim=0)) for k, v in flat.items()} | {
            f"norm_{k}": float(v.norm()) for k, v in {"class": c, **flat}.items()}

    def fit(self, primitives, y, environment):
        w, a, b, c = self.weights
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        primitives, labels = np.asarray(primitives, dtype=float), np.asarray(y)
        if not np.isin(labels, (0, 1)).all():
            raise ValueError("Masked holdout labels reached training")
        clean = features(primitives)
        self.scaler.fit(clean)
        x = self._scale(clean)
        changed_copy = b or c
        copies = [self._scale(features(perturb(primitives, self.strength, rng))) for _ in range(3)] if changed_copy and not self.search else None
        y = torch.from_numpy(labels.astype(np.float32))
        environment = torch.from_numpy(np.asarray(environment))
        weight = torch.where(y == 1, len(y) / (2 * y.sum()), len(y) / (2 * (1 - y).sum()))
        h = self.cfg["hidden"]
        self.net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], h), torch.nn.SiLU(), torch.nn.Linear(h, h), torch.nn.SiLU(),
                                       torch.nn.Linear(h, 1))
        params = list(self.net.parameters())
        base = dict(zip(PARTS, (w, a, b, c)))
        log_var = {k: torch.zeros((), requires_grad=True) for k in PARTS if base[k]}
        groups = [dict(params=params)] + ([dict(params=list(log_var.values()), weight_decay=0.0, lr=0.01)] if self.mode == "uncertainty" else [])
        optimizer = torch.optim.AdamW(groups, lr=self.cfg["learning_rate"], weight_decay=self.cfg["weight_decay"])
        bce = torch.nn.functional.binary_cross_entropy_with_logits
        self.history, scale, step = [], base, 0
        for epoch in range(self.cfg["epochs"]):
            if changed_copy and self.search:
                xadv = self._scale(features(self._adversarial(primitives, labels, epoch, rng)))
            elif changed_copy:
                xadv = copies[epoch % 3]
            xclean = self._scale(features(sensor_error(primitives, 0.05, 0.05, rng))) if self.sensor_noise and epoch % 2 else x
            total, note = {}, {}
            for i, batch in enumerate(torch.from_numpy(rng.permutation(len(y))).split(self.cfg["batch"])):
                xb, yb = xclean[batch].requires_grad_(bool(c)), y[batch]
                out = self.net(xb)[:, 0]
                each = bce(out, yb, reduction="none") * weight[batch]
                parts = {"class": each.mean()}
                if a:
                    env = environment[batch]
                    parts["generalization"] = torch.stack([each[env == e].mean() for e in environment.unique() if (env == e).any()]).var(unbiased=False)
                if changed_copy:
                    xp = xadv[batch].requires_grad_(bool(c))
                    changed = self.net(xp)[:, 0]
                    if b:
                        parts["robustness"] = (bce(changed, yb, reduction="none") * weight[batch]).mean()
                        if self.pairing:
                            parts["robustness"] = parts["robustness"] + self.pairing * ((out - changed) ** 2 * weight[batch]).mean()
                    if c:
                        g = torch.autograd.grad(out.sum(), xb, create_graph=True)[0] * xb
                        gp = torch.autograd.grad(changed.sum(), xp, create_graph=True)[0] * xp
                        parts["explanation"] = (1 - torch.nn.functional.cosine_similarity(g, gp, dim=1)).mean()
                if self.mode == "gradnorm" and step % 10 == 0:
                    new = self._balance(parts, base, params)
                    scale = new if step == 0 else {k: 0.9 * scale[k] + 0.1 * new[k] for k in new}
                if self.diagnose and i == 0:
                    note = self._conflict(parts, params)
                if self.mode == "uncertainty":
                    loss = sum(base[k] * torch.exp(-log_var[k].clamp(-2, 2)) * v + log_var[k].clamp(-2, 2) for k, v in parts.items())
                else:
                    loss = parts["class"] if scale["class"] == 1 else scale["class"] * parts["class"]
                    for k in PARTS[1:]:
                        if k in parts:
                            loss = loss + scale[k] * parts[k]
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                step += 1
                for k, v in parts.items():
                    total[k] = total.get(k, 0.0) + float(v.detach())
            self.history.append({"epoch": epoch, **{k: v / (i + 1) for k, v in total.items()}, **note,
                                 **({f"weight_{k}": float(torch.exp(-v.detach().clamp(-2, 2))) for k, v in log_var.items()}
                                    if self.mode == "uncertainty" else {f"weight_{k}": scale[k] for k in parts})})
        return self
