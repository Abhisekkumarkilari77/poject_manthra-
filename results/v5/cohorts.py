"""Register known benchmarks and keep the independent study closed pending authorization and design."""
from .base import (
    P,
    MAN,
    OUT,
    D,
    signals,
    inventory,
    token,
    sha,
    table,
    atomic,
    save,
    check,
)
from itertools import combinations
import numpy as np
import yaml
from scipy.stats import t


def design():
    # Illustrative site-level paired mean test. The loss and workload safeguards
    # are deliberately explicit assumptions. No deployment limit is inferred.
    rng = np.random.default_rng(P["execution"]["bootstrap_seed"])
    trials = 10000
    for n in (8, 16, 32, 64):
        noise = rng.normal(size=(trials, n, 4))
        complete = rng.random((trials, n)) >= 0.10
        k = complete.sum(axis=1)
        for gain in (0.02, 0.05):
            effects = noise * np.array([0.08, 0.04, 0.03, 0.01]) + [gain, 0, 0.02, 0.20]
            avg = (effects * complete[:, :, None]).sum(axis=1) / np.maximum(k, 1)[
                :, None
            ]
            sd = np.sqrt(
                (((effects - avg[:, None, :]) ** 2) * complete[:, :, None]).sum(axis=1)
                / np.maximum(k - 1, 1)[:, None]
            )
            err = (
                t.ppf(0.95, np.maximum(k - 1, 1))[:, None]
                * sd
                / np.sqrt(np.maximum(k, 1))[:, None]
            )
            benefit = (avg[:, 0] - err[:, 0] > 0.01) & (k > 1)
            fpr = (avg[:, 1] + err[:, 1] <= 0.02) & (k > 1)
            loss = (avg[:, 2] + err[:, 2] <= 0.05) & (k > 1)
            load = (avg[:, 3] + err[:, 3] <= 0.21) & (k > 1)
            yield dict(
                scenario="illustrative_only",
                sites=n,
                trials=trials,
                missing_class_probability=0.10,
                true_gain=gain,
                gain_sd=0.08,
                superiority_margin=0.01,
                max_fpr_increase=0.02,
                max_recall_loss=0.05,
                max_review=0.21,
                benefit=benefit.mean(),
                fpr=fpr.mean(),
                loss=loss.mean(),
                workload=load.mean(),
                joint=(benefit & fpr & loss & load).mean(),
            )


def run():
    inv = inventory()
    examples = list(inv.drop_duplicates("target_digest").itertuples())
    groups = {
        r.target_digest: np.unique(signals(r, "target")["group"]) for r in examples
    }
    registry = []
    for r in examples:
        registry.append(
            dict(
                dataset=r.target,
                cohort=r.target_digest,
                feature_hash=r.feature_digest,
                records=r.target_rows,
                role="historical",
                uses=(inv.target_digest == r.target_digest).sum(),
                provenance="recovered_network_only"
                if r.target == "ton"
                else "historical_benchmark",
                independent=False,
                authorized_confirmation=False,
            )
        )
    table("cohort_registry", registry)
    table(
        "overlap_audit",
        [
            dict(
                a=a,
                b=b,
                shared_rounded_groups=len(
                    np.intersect1d(groups[a], groups[b], assume_unique=True)
                ),
                group_count_a=len(groups[a]),
                group_count_b=len(groups[b]),
            )
            for a, b in combinations(groups, 2)
        ],
    )
    table("power_design", list(design()))
    study = dict(P["independent_confirmation"])
    study.update(
        alpha=D["alpha"],
        required_fields=[
            "permission",
            "anonymous_site_id",
            "sensor_provenance",
            "period",
            "aggregation",
            "units",
            "label_source",
            "benign_count",
            "attack_count",
            "overlap_review",
            "artifact_digest",
            "prior_use",
            "grouping_unit",
        ],
        lock_requirements=[
            "minimum_class_counts",
            "paired_exclusions",
            "model_digest",
            "comparator_digest",
            "preprocessing",
            "thresholds",
            "referral_rule",
            "missing_field_policy",
            "multiplicity",
        ],
    )
    dest = OUT / "confirmation_protocol.yaml"
    with atomic(dest) as tmp:
        tmp.write_text(yaml.safe_dump(study, sort_keys=False), encoding="utf8")
    save(
        MAN / "confirmation_lock.json",
        dict(
            status="pending",
            locked=False,
            confirmation_labels_opened=False,
            independent_sites=0,
            protocol=sha(dest),
            unresolved=[k for k, v in study["unresolved"].items() if v is None],
            reason="All available evaluated cohorts have already informed development. No authorized independent registry was supplied.",
        ),
    )
    print(
        "Registry",
        len(registry),
        "historical samples, zero independent confirmation sites",
    )
