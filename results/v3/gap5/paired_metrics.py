"""Matched, non-operational reliability measurements. No raw attributions are exported."""
import numpy as np
import pandas as pd
from paired_replay import OUT, CONDITIONS, ADV, sha, require, digest, write_json
from src.explainability.reliability import topk, cosine, rank_corr, consistency


def overlaps(a, b, k):
    left = topk(a, k)
    right = topk(b, k)
    common = (left[:, :, None] == right[:, None, :]).any(axis=2).sum(axis=1)
    return common / (2 * k - common), common / k


def gaps(rf, x, phi, bg, random_columns):
    x = np.asarray(x, dtype=np.float32)
    baseline = rf.predict_proba(x)[:, 1]

    def shift(indices):
        masked = x.copy()
        masked[np.arange(len(x))[:, None], indices] = bg[indices]
        return np.abs(baseline - rf.predict_proba(masked)[:, 1])

    return shift(topk(phi, 3)) - shift(random_columns)


def export_pairs(tag, lineage, g, ids, identity, match, rev, raw, x, phi, rf, bg):
    rng = np.random.default_rng(lineage["seed"])
    cols = np.array([rng.choice(6, 3, replace=False) for _ in ids])
    fidelity = [
        gaps(rf, m, p, bg, cols if i != 4 else cols[rev]) for i, (m, p) in enumerate(zip(x, phi))
    ]
    raw_hash = [np.array([sha(row) for row in df.to_numpy()]) for df in raw]
    phi_hash = [np.array([sha(row) for row in a]) for a in phi]
    groups = g.drop_duplicates("orig_flow_id").target_group_hash.to_numpy()
    batches = []
    for name, j in zip(CONDITIONS, [0, 2, 3, 4]):
        i = 0 if j == 0 else 1
        idx = rev if name == ADV else np.arange(len(ids))
        left, right = phi[i][idx], phi[j]
        require(
            left.shape == right.shape and np.isfinite(left).all() and np.isfinite(right).all(),
            "Nonfinite or misaligned SHAP",
        )
        jac3, frac3 = overlaps(left, right, 3)
        jac5, frac5 = overlaps(left, right, 5)
        original = identity if i == 0 else ids[idx]
        other = match if j == 3 else original
        z = pd.DataFrame(
            dict(
                experiment=lineage["experiment"],
                seed=lineage["seed"],
                condition=name,
                orig_flow_id=original,
                comparison_id=other,
                reference_partition="source_fval" if i == 0 else "target_test",
                target_group_hash=groups[idx] if i else "source",
                record_index=g.record_index.to_numpy() if j == 4 else -1,
                run_id=lineage["run_id"],
                model_hash=lineage["model_hash"],
                feature_mapping_hash=lineage["feature_mapping_hash"],
                bg_hash=lineage["bg_hash"],
                bg_sha256=lineage["bg_sha256"],
                comparison_bg_sha256=lineage["bg_sha256"],
                clean_input_sha256=raw_hash[i][idx],
                comparison_input_sha256=raw_hash[j],
                clean_phi_sha256=phi_hash[i][idx],
                comparison_phi_sha256=phi_hash[j],
                stability_cosine=cosine(left, right),
                stability_spearman=rank_corr(left, right),
                stability_overlap_k3=jac3,
                stability_overlap_k5=jac5,
                intersection_over_k3=frac3,
                intersection_over_k5=frac5,
                clean_fidelity_gap=fidelity[i][idx],
                cond_fidelity_gap=fidelity[j],
                fidelity_degradation=fidelity[i][idx] - fidelity[j],
                consistency_cosine=consistency(x[j], right, n_neighbors=5),
                clean_consistency_cosine=consistency(x[i], phi[i], n_neighbors=5),
                exclusion_code="included",
            )
        )
        batches.append(z)
    path = OUT / f"phase2/{tag}.csv"
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    pd.concat(batches, ignore_index=True).to_csv(tmp, index=False)
    tmp.replace(path)
    write_json(
        path.with_suffix(".json"),
        dict(csv_sha256=digest(path), lineage_sha256=digest(OUT / f"phase1/{tag}.json")),
    )
