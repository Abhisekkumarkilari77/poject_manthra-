"""Source development only. Leave one attack-bearing CIC training day out."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.covariance import LedoitWolf
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits

from scripts.v9_development import partitions, view, aurc, OUT
from src.models.protocol_experts import ProtocolExpertClassifier
from src.models.group_dro import GroupDROProtocolExperts


def neural(x, y, domain, z, seed, objective):
    import torch
    import torch.nn.functional as F
    from torch import nn

    torch.manual_seed(seed)
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    x = torch.tensor(x, dtype=torch.float32)
    z = torch.tensor(z, dtype=torch.float32)
    net = nn.Sequential(nn.Linear(x.shape[1], 32), nn.ReLU(), nn.Linear(32, 12))
    head = nn.Linear(12, 1)
    opt = torch.optim.Adam([*net.parameters(), *head.parameters()], lr=0.004)
    # Equal numbers of Monday benign, other-day benign, and other-day attacks.
    pools = [np.flatnonzero(a) for a in [domain == 0, (domain == 1) & (y == 0), y == 1]]
    if not all(map(len, pools)):
        raise ValueError("Missing support for class-conditional alignment")
    for _ in range(120):
        idx = np.concatenate([rng.choice(pool, size=48) for pool in pools])
        rep = net(x[idx])
        label = torch.tensor(y[idx], dtype=torch.float32)
        loss = F.binary_cross_entropy_with_logits(
            head(rep).ravel(), label, pos_weight=torch.tensor(2.0)
        )
        if objective == "contrastive":
            unit = F.normalize(rep, dim=1)
            diag = torch.eye(len(idx), dtype=torch.bool)
            pos = (label[:, None] == label[None, :]) & ~diag
            logits = (unit @ unit.T / 0.2).masked_fill(diag, -1e6)
            loss = (
                loss - 0.15 * ((logits.log_softmax(1) * pos).sum(1) / pos.sum(1)).mean()
            )
        if objective == "benign_coral":
            a, b = rep[:48], rep[48:96]
            loss = loss + 0.1 * ((torch.cov(a.T) - torch.cov(b.T)) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return head(net(z)).ravel().sigmoid().numpy()


def frontier(y, p):
    """Diagnostic upper envelope on a source day, never a deployed threshold."""
    f, r, _ = roc_curve(y, p, drop_intermediate=False)
    return dict(
        auc=roc_auc_score(y, p),
        recall_at_05=max(r[f <= 0.05]),
        recall_at_10=max(r[f <= 0.1]),
        recall_at_20=max(r[f <= 0.2]),
        possible=bool(((r >= 0.65) & (f <= 0.2) & ((1 + r - f) / 2 >= 0.65)).any()),
    )


def run():
    days = partitions()[:3]
    rows = []
    with threadpool_limits(limits=1):
        for held in (1, 2):
            train = pd.concat([days[0], days[3 - held]], ignore_index=True)
            dev = days[held]
            y = train.label.to_numpy()
            target = dev.label.to_numpy()
            scale = StandardScaler().fit(view(train))
            x = np.clip(scale.transform(view(train)), -8, 8)
            z = np.clip(scale.transform(view(dev)), -8, 8)
            proto = lambda d: np.select(
                [d.protocol == 6, d.protocol == 17, d.protocol == 1], [0, 1, 2], 3
            )
            tr, te = proto(train), proto(dev)
            dom = (
                (train.capture_id != days[0].capture_id.iloc[0]).astype(int).to_numpy()
            )
            b = x[y == 0]
            mah = LedoitWolf().fit(b).mahalanobis(z)
            name = dev.capture_id.iloc[0]
            for seed in [11, 22, 42]:
                rng = np.random.default_rng(seed)
                ids = rng.choice(len(b), min(5000, len(b)), replace=False)
                ae = MLPRegressor(
                    hidden_layer_sizes=(10,),
                    early_stopping=True,
                    random_state=seed,
                    max_iter=60,
                ).fit(b[ids] + rng.normal(0, 0.05, b[ids].shape), b[ids])
                residual = ((ae.predict(z) - z) ** 2).mean(1)
                forest = ExtraTreesClassifier(
                    n_estimators=40,
                    min_samples_leaf=4,
                    random_state=seed,
                    class_weight="balanced",
                    n_jobs=1,
                ).fit(x, y)
                base = forest.predict_proba(z)[:, 1]
                votes = np.std(
                    [tree.predict_proba(z)[:, 1] for tree in forest.estimators_], axis=0
                )
                err = (base >= 0.5) != target
                experts = ProtocolExpertClassifier(max_iter=45, random_state=seed).fit(
                    x, y, tr
                )
                dro = GroupDROProtocolExperts(rounds=2, random_state=seed).fit(
                    x, y, tr, 2 * dom + y
                )
                probs = dict(
                    trees=base,
                    experts=experts.predict_proba(z, te)[:, 1],
                    group_dro=dro.predict_proba(z, te)[:, 1],
                    mahalanobis=mah,
                    denoising_ae=residual,
                )
                for obj in ("balanced_mlp", "contrastive", "benign_coral"):
                    probs[obj] = neural(x, y, dom, z, seed, obj)
                for model, p in probs.items():
                    rows.append(
                        dict(
                            held_source_day=name,
                            seed=seed,
                            model=model,
                            n=len(dev),
                            attack=int(target.sum()),
                            **frontier(target, p)
                        )
                    )
                for label, r in [
                    ("mahalanobis", mah),
                    ("denoising_ae", residual),
                    ("vote_std", votes),
                ]:
                    rows.append(
                        dict(
                            held_source_day=name,
                            seed=seed,
                            model="tree_error_" + label,
                            n=len(dev),
                            attack=int(target.sum()),
                            error_aurc=aurc(err, r),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "source_models.csv", index=False)


if __name__ == "__main__":
    run()
