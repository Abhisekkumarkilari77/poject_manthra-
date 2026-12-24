"""Chronological development study on locally recovered UNSW captures only."""
import json
from pathlib import Path
import itertools
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve
from threadpoolctl import threadpool_limits

from scripts.v9_integrity import OUT, digest, save
from scripts.v9_mapping import keys
from scripts.v9_development import view, metrics, aurc
from src.proposed.flows import UNIFORM
from src.defense.joint_risk.conditional_risk_heads import ConditionalRiskEstimator
from src.defense.joint_risk.feasibility_certificate import (
    compute_feasibility_certificate,
)
from src.defense.pareto_optimizer import exact_pareto_search
from src.defense.selective_policies import (
    evaluate_selective_mask,
    class_conditional_accept,
)


def split():
    folder = OUT / "unsw"
    manifests = [json.loads(p.read_text()) for p in folder.glob("*manifest.json")]
    manifests.sort(
        key=lambda m: int(m["member"]["member"].split("/")[-1].split(".")[0])
    )
    names = [m["member"]["member"].split("/")[-1] for m in manifests]
    if names != [f"{i}.pcap" for i in [1, 10, 11, 12, 13, 14, 15, 16]]:
        raise ValueError(
            "Development design requires the eight original verified members"
        )
    frames = []
    audit = []
    prior_connections = set()
    prior_signatures = set()
    end = 0
    for i, m in enumerate(manifests):
        if not m["member"]["verified"] or not all(
            digest(folder / name) == sha for name, sha in m["hashes"].items()
        ):
            raise ValueError("Invalid provenance")
        f = pd.read_parquet(m["features_parquet"])
        meta = pd.read_parquet(m["meta_parquet"])
        label = pd.read_parquet(
            folder / (m["capture_id"] + "_candidate_labels.parquet")
        )
        if not label.pcap_sha256.eq(m["pcap_sha256"]).all() or not meta.flow_id.equals(
            f.flow_id
        ):
            raise ValueError("Misaligned identities")
        f["connection"] = keys(
            meta.src_ip, meta.src_port, meta.dst_ip, meta.dst_port, f.protocol
        )
        f["last"] = meta.bidirectional_last_seen_ms
        f["signature"] = pd.util.hash_pandas_object(f[UNIFORM], index=False)
        # Reserve one active timeout at both edges to exclude split connections.
        valid = (f.first_seen_ms >= f.first_seen_ms.min() + 120000) & (
            f["last"] <= f["last"].max() - 120000
        )
        keep = (
            valid
            & ~f.connection.isin(prior_connections)
            & ~f.signature.isin(prior_signatures)
        )
        d = f.loc[keep].merge(label, on="flow_id", validate="one_to_one")
        prior_connections.update(f.connection)
        prior_signatures.update(f.signature)
        if d.empty or d.first_seen_ms.min() <= end or not d.label.isin([0, 1]).all():
            raise ValueError("Empty, overlapping or invalid capture")
        end = int(d["last"].max())
        d["part"] = i
        frames.append(d)
        audit.append(
            dict(
                capture=names[i],
                sha256=m["pcap_sha256"],
                role=(
                    "train"
                    if i < 4
                    else ["calibration", "policy", "development", "development"][i - 4]
                ),
                matches=len(label),
                retained=len(d),
                start=int(d.first_seen_ms.min()),
                end=end,
            )
        )
    for a, b in itertools.combinations(frames, 2):
        if set(a.connection) & set(b.connection) or set(a.signature) & set(b.signature):
            raise ValueError("Shared connection or predictor signature")
    save("unsw_split.json", audit)
    return frames


def conformal_cut(scores, alpha):
    k = int(np.ceil((len(scores) + 1) * (1 - alpha)))
    return float(np.sort(scores)[k - 1]) if k <= len(scores) else 1.0


def train_model(train, cal, seed):
    x = view(train)
    benign = x[train.label.to_numpy() == 0]
    tree = ExtraTreesClassifier(
        n_estimators=40,
        min_samples_leaf=4,
        class_weight="balanced",
        n_jobs=1,
        random_state=seed,
    ).fit(x, train.label)
    raw = tree.predict_proba(view(cal))[:, 1:2]
    platt = LogisticRegression(C=10).fit(raw, cal.label)
    scale = StandardScaler().fit(benign)
    ref = scale.transform(benign)
    sample = np.random.default_rng(seed).choice(
        len(ref), min(2000, len(ref)), replace=False
    )
    nn = NearestNeighbors(n_neighbors=15, algorithm="brute", n_jobs=1).fit(ref[sample])
    project = {}
    for protocol in [6, 17]:
        group = ref[train.protocol.to_numpy()[train.label.to_numpy() == 0] == protocol]
        project[protocol] = PCA(n_components=8, svd_solver="full").fit(
            group if len(group) >= 50 else ref
        )

    def predict(d):
        z = view(d)
        p = platt.predict_proba(tree.predict_proba(z)[:, 1:2])[:, 1]
        q = np.clip(p, 1e-10, 1 - 1e-10)
        entropy = -q * np.log(q) - (1 - q) * np.log(1 - q)
        uz = np.clip(scale.transform(z), -12, 12)
        distances = nn.kneighbors(uz)[0]
        distance = np.log1p((distances[:, :3].mean(1) + distances.mean(1)) / 2)
        residual = np.full(len(d), np.nan)
        for proto, proj in project.items():
            mask = d.protocol.to_numpy() == proto
            if not mask.any():
                continue
            part = uz[mask]
            residual[mask] = np.mean(
                (part - proj.inverse_transform(proj.transform(part))) ** 2, axis=1
            )
        if not np.isfinite(residual).all():
            raise ValueError("Unexpected protocol")
        return p, np.column_stack((entropy, distance, np.log1p(residual)))

    return predict, tree, platt


def select(y, p, cap):
    f, r, t = roc_curve(y, p, drop_intermediate=False)
    feasible = (f <= cap) & np.isfinite(t)
    if not feasible.any():
        return None
    # Highest recall then smallest false positive rate then highest threshold.
    idx = np.flatnonzero(feasible)
    return float(t[idx[np.lexsort((-t[idx], f[idx], -r[idx]))[0]]])


def run():
    frames = split()
    rows = []
    risk = []
    selective = []
    with threadpool_limits(limits=1):
        for seed in [11, 22, 42]:
            # Expanding windows. Fit and calibration precede each OOF capture.
            folds = []
            for i in (2, 3):
                fn, _, _ = train_model(pd.concat(frames[: i - 1]), frames[i - 1], seed)
                p, s = fn(frames[i])
                folds.append((p, s, frames[i].label.to_numpy(), np.full(len(p), i)))
            probs, signals, labels, groups = [np.concatenate(v) for v in zip(*folds)]
            risk_scale = StandardScaler().fit(signals)
            heads = {
                k: ConditionalRiskEstimator(
                    use_group_dro=k == "dro", random_state=seed
                ).fit(risk_scale.transform(signals), probs >= 0.5, labels, groups)
                for k in ["ranking", "dro"]
            }
            model, tree, platt = train_model(pd.concat(frames[:4]), frames[4], seed)
            source = frames[5]
            ps, ss = model(source)
            ys = source.label.to_numpy()
            cuts = {cap: select(ys, ps, cap) for cap in [0.05, 0.10]}
            negative = conformal_cut(ps[ys == 0], 0.10)
            positive = conformal_cut(1 - ps[ys == 1], 0.10)

            def risks(p, s):
                x = risk_scale.transform(s)
                ans = {k: s[:, j] for j, k in enumerate("UDV")}
                for k, head in heads.items():
                    ans[k] = head.predict_error_risk(x)
                    ans[k + "_conditional"] = head.predict_conditional_risk(x, p >= 0.5)
                return ans

            rs = risks(ps, ss)
            losses = {k: aurc((ps >= 0.5) != ys, v) for k, v in rs.items()}
            chosen = min(["U", "D", "V", "ranking", "dro"], key=losses.get)
            policies = []
            for cov, cap in [(0.8, 0.1), (0.95, 0.15)]:
                oracle = compute_feasibility_certificate(ys, ps >= 0.5, cov, cap)
                if not oracle["oracle_feasible"]:
                    policies.append(
                        dict(
                            target=cov, cap=cap, feasible=False, reason="source_oracle"
                        )
                    )
                    continue
                spec = exact_pareto_search(
                    rs["ranking_conditional"],
                    ys,
                    ps >= 0.5,
                    np.ones(len(ps), bool),
                    cov,
                    cap,
                )
                policies.append(
                    dict(
                        target=cov,
                        cap=cap,
                        feasible=spec["feasible"],
                        tau0=spec["tau_0"] if np.isfinite(spec["tau_0"]) else None,
                        tau1=spec["tau_1"] if np.isfinite(spec["tau_1"]) else None,
                    )
                )
            save(
                f"unsw_freeze_{seed}.json",
                dict(
                    seed=seed,
                    cuts=cuts,
                    policies=policies,
                    class_quantiles=[negative, positive],
                    source_losses=losses,
                    chosen=chosen,
                    classifier=tree.get_params(),
                    calibrator=[platt.coef_.tolist(), platt.intercept_.tolist()],
                    split_sha256=digest(OUT / "unsw_split.json"),
                    script_sha256=digest(Path(__file__)),
                ),
            )
            for i in (6, 7):
                d = frames[i]
                p, s = model(d)
                risk_scores = risks(p, s)
                pred = p >= 0.5
                # Only evaluation below this point uses held labels.
                y = d.label.to_numpy()
                common = dict(seed=seed, capture=i + 9, n=len(y), attacks=int(y.sum()))
                for cap, t in cuts.items():
                    if t is None:
                        rows.append(dict(**common, source_cap=cap, gate=False))
                        continue
                    m = metrics(y, p, t)
                    rows.append(
                        dict(
                            **common,
                            source_cap=cap,
                            threshold=t,
                            **m,
                            gate=m["ba"] >= 0.65
                            and m["recall"] >= 0.65
                            and m["fpr"] <= 0.20
                            and not m["collapsed"],
                        )
                    )
                for k, v in risk_scores.items():
                    risk.append(
                        dict(
                            **common,
                            method=k,
                            source_selected=chosen == k,
                            aurc=aurc(pred != y, v),
                            constant=bool(np.ptp(v) == 0),
                        )
                    )
                single = ((p <= negative) ^ (1 - p <= positive)) & (
                    pred == (1 - p <= positive)
                )
                for policy in policies:
                    for name in ["mondrian", "pareto"]:
                        row = dict(
                            **common,
                            method=name,
                            target=policy["target"],
                            fpr_limit=policy["cap"],
                        )
                        selective.append(row)
                        if name == "pareto" and not policy["feasible"]:
                            row["joint_pass"] = False
                            continue
                        mask = (
                            single
                            if name == "mondrian"
                            else class_conditional_accept(
                                risk_scores["ranking_conditional"],
                                pred,
                                *[
                                    policy[k] if policy[k] is not None else -np.inf
                                    for k in ["tau0", "tau1"]
                                ],
                            )
                        )
                        m = evaluate_selective_mask(y, pred, mask)
                        if not (mask & (y == 0)).any():
                            m["accepted_fpr"] = np.nan
                        if not (mask & (y == 1)).any():
                            m["accepted_recall"] = np.nan
                        base = pred[y == 1].mean()
                        row.update(
                            **m,
                            base_recall=base,
                            joint_pass=m["coverage"] >= policy["target"]
                            and m["accepted_fpr"] <= policy["cap"]
                            and m["auto_recall"] >= base,
                        )
                pd.DataFrame(
                    dict(flow_id=d.flow_id, y=y, p=p, **risk_scores)
                ).to_parquet(OUT / f"unsw_dev_{i+9}_{seed}.parquet", index=False)
            print("Completed UNSW temporal development seed", seed, flush=True)
    for name, data in [("classifier", rows), ("risk", risk), ("selective", selective)]:
        pd.DataFrame(data).to_csv(OUT / ("unsw_" + name + ".csv"), index=False)


if __name__ == "__main__":
    run()
