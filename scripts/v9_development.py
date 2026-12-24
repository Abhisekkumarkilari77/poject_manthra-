"""CIC-only diagnostic. Friday is a historical development cohort."""
import itertools
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from src.proposed.flows import UNIFORM
from src.data.uniform_ground_truth import CIC_DAY_CSV_MAP
from src.defense.joint_risk.feasibility_certificate import (
    compute_feasibility_certificate,
)
from scripts.v9_integrity import OUT, save


def aurc(error, risk):
    # Expected cumulative error under uniform order within each tied score
    score, inv, counts = np.unique(risk, return_inverse=True, return_counts=True)
    e = np.bincount(inv, weights=error) / counts
    return float(
        np.mean(np.cumsum(np.repeat(e, counts)) / np.arange(1, len(error) + 1))
    )


def view(d):
    x = np.log1p(d[UNIFORM].to_numpy(float))
    ratios = np.column_stack(
        [
            d["src2dst_" + v] / d["bidirectional_" + v].clip(lower=1)
            for v in ["packets", "bytes", "duration_ms"]
        ]
    )
    return np.column_stack([x, ratios])


def scores(train, test, seed, kind):
    x, z = view(train), view(test)
    if kind == "baseline":
        x, z = x[:, :35], z[:, :35]
    y = train.label.to_numpy()
    model = ExtraTreesClassifier(
        n_estimators=48,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=seed,
        n_jobs=1,
    ).fit(x, y)
    p = model.predict_proba(z)[:, 1]
    if kind == "baseline":
        return model, p, None
    scaler = StandardScaler().fit(x[y == 0])
    b = scaler.transform(x[y == 0])
    t = np.clip(scaler.transform(z), -12, 12)
    dist = np.mean(t**2, axis=1)
    v = np.zeros(len(t))
    for proto in np.unique(test.protocol):
        group = b[train.protocol.to_numpy()[y == 0] == proto]
        sub = t[test.protocol == proto]
        proj = PCA(n_components=8, svd_solver="full").fit(
            group if len(group) > 50 else b
        )
        v[test.protocol == proto] = np.mean(
            (sub - proj.inverse_transform(proj.transform(sub))) ** 2, axis=1
        )
    q = p.clip(1e-9, 1 - 1e-9)
    return (
        model,
        p,
        np.column_stack(
            [-q * np.log(q) - (1 - q) * np.log1p(-q), np.log1p(dist), np.log1p(v)]
        ),
    )


def metrics(y, p, t):
    tn, fp, fn, tp = map(int, confusion_matrix(y, p >= t, labels=[0, 1]).ravel())
    rec = tp / (tp + fn)
    fpr = fp / (fp + tn)
    return dict(
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        recall=rec,
        fpr=fpr,
        ba=(1 + rec - fpr) / 2,
        auc=float(roc_auc_score(y, p)),
        collapsed=not (tp + fp and tn + fn),
    )


def partitions():
    frames = [pd.read_parquet(OUT / (k + ".parquet")) for k in CIC_DAY_CSV_MAP]
    seen = set()
    audit = []
    for d in frames:
        if len(d) == 0:
            raise ValueError("Empty capture")
        d["signature"] = pd.util.hash_pandas_object(d[UNIFORM], index=False)
    used = set()
    for i, d in enumerate(frames):
        keep = ~d.connection.isin(seen) & ~d.signature.isin(used)
        frames[i] = d.loc[keep].copy()
        seen.update(d.connection)
        used.update(d.signature)
        audit.append(
            dict(
                day=d.capture_id.iloc[0],
                remaining=int(keep.sum()),
                removed=int((~keep).sum()),
                start=int(d.first_seen_ms.min()),
                end=int((d.first_seen_ms + d.bidirectional_duration_ms).max()),
            )
        )
    save("development_split.json", audit)
    if any(a["end"] >= b["start"] for a, b in zip(audit, audit[1:])):
        raise ValueError("Overlapping capture periods")
    return frames


def run():
    frames = partitions()
    train = pd.concat(frames[:3], ignore_index=True)
    cal, test = frames[3:]
    rows = []
    ablations = []
    certs = []
    for seed in [11, 22, 42]:
        for kind in ["baseline", "multiview"]:
            model, pc, sc = scores(train, cal, seed, kind)
            f, r, t = roc_curve(cal.label, pc, drop_intermediate=False)
            valid = (f <= 0.2) & np.isfinite(t)
            if not valid.any():
                raise ValueError("No nonempty source operating point")
            threshold = float(t[np.argmax(np.where(valid, r - f, -np.inf))])
            cm = metrics(cal.label, pc, threshold)
            rows.append(
                dict(
                    seed=seed,
                    model=kind,
                    day="Thursday calibration",
                    threshold=threshold,
                    **cm,
                )
            )
            heads = {}
            if kind == "multiview":
                # Two attack-bearing training days allow two honest leave-day-out folds.
                folds = []
                for i in [1, 2]:
                    fit = pd.concat([frames[0], frames[3 - i]], ignore_index=True)
                    _, p, s = scores(fit, frames[i], seed, kind)
                    folds.append((s, (p >= 0.5) != frames[i].label.to_numpy()))
                signals = np.vstack([v[0] for v in folds])
                errors = np.concatenate([v[1] for v in folds])
                weights = np.concatenate(
                    [np.full(len(v[1]), len(errors) / (2 * len(v[1]))) for v in folds]
                )
                for size in range(1, 4):
                    for cols in itertools.combinations(range(3), size):
                        heads[cols] = LogisticRegression(max_iter=400).fit(
                            signals[:, cols], errors, sample_weight=weights
                        )
                cal_err = (pc >= 0.5) != cal.label.to_numpy()
                validation = {
                    c: aurc(cal_err, h.predict_proba(sc[:, c])[:, 1])
                    for c, h in heads.items()
                }
                chosen = min([c for c in heads if len(c) != 2], key=validation.get)
                save(
                    f"freeze_{seed}.json",
                    dict(
                        threshold=threshold,
                        chosen=list(chosen),
                        source_aurc={str(k): v for k, v in validation.items()},
                        feature_order=UNIFORM,
                        risk_classifier_threshold=0.5,
                    ),
                )
            # Fixed configuration, no search on Friday labels.
            _, p, s = scores(train, test, seed, kind)
            y = test.label.to_numpy()
            rows.append(
                dict(
                    seed=seed,
                    model=kind,
                    day="Friday development",
                    threshold=threshold,
                    **metrics(y, p, threshold),
                )
            )
            if kind == "baseline":
                continue
            err = (p >= 0.5) != y
            for cols, h in heads.items():
                risk = h.predict_proba(s[:, cols])[:, 1]
                ablations.append(
                    dict(
                        seed=seed,
                        signals="".join("UDV"[j] for j in cols),
                        source_selected=cols == chosen,
                        cal_aurc=validation[cols],
                        friday_aurc=aurc(err, risk),
                        constant=bool(np.ptp(risk) == 0),
                    )
                )
            for cov, cap in [(0.8, 0.1), (0.95, 0.15)]:
                certs.append(
                    dict(
                        seed=seed,
                        **compute_feasibility_certificate(y, p >= threshold, cov, cap),
                    )
                )
            pd.DataFrame(
                dict(
                    flow_id=test.flow_id,
                    y=y,
                    p=p,
                    threshold=threshold,
                    risk=heads[chosen].predict_proba(s[:, chosen])[:, 1],
                )
            ).to_parquet(OUT / f"friday_{seed}.parquet", index=False)
    pd.DataFrame(rows).to_csv(OUT / "development.csv", index=False)
    pd.DataFrame(ablations).to_csv(OUT / "ABLATION_STUDY_RESULTS.csv", index=False)
    save("development_oracles.json", certs)


if __name__ == "__main__":
    run()
