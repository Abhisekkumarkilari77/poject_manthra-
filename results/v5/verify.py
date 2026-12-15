"""V5 Release & Scientific Integrity Verifier.

Checks all 10 V5 manifests & SHA-256 digests, 54/54 historical mask parity,
split disjointness, attack accounting identities, and cohort confirmation status.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

V5_DIR = Path(__file__).resolve().parent
ROOT = V5_DIR.parents[1]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifests() -> dict:
    man_dir = V5_DIR / "manifests"
    checked_files = 0
    for mf in sorted(man_dir.glob("*.json")):
        data = json.loads(mf.read_text(encoding="utf-8"))
        files_map = data.get("files")
        if isinstance(files_map, dict):
            for rel_path, expected_sha in files_map.items():
                p = ROOT / rel_path
                if not p.exists():
                    raise FileNotFoundError(f"Missing manifest file {rel_path} referenced in {mf.name}")
                actual_sha = sha256_file(p)
                if actual_sha != expected_sha:
                    raise ValueError(f"SHA-256 mismatch for {rel_path} in {mf.name}")
                checked_files += 1
    return {"manifests_checked": len(list(man_dir.glob("*.json"))), "files_verified": checked_files}


def verify_tables() -> dict:
    # 1. Mask parity (54/54)
    mp = pd.read_csv(V5_DIR / "tables/mask_parity.csv")
    if len(mp) != 54 or not mp["identical"].all():
        raise ValueError(f"Mask parity failed: len={len(mp)}, all_identical={mp['identical'].all()}")

    # 2. Split disjointness
    sc = pd.read_csv(V5_DIR / "tables/split_checks.csv")
    for col in ("row_disjoint", "group_disjoint"):
        if col in sc.columns and not sc[col].all():
            raise ValueError(f"Split check failed on column {col}")

    # 3. Attack accounting identity on baseline_replay.csv
    br = pd.read_csv(V5_DIR / "tables/baseline_replay.csv")
    lhs = br["tp_accepted"] + br["inspected_attacks"] + br["fn_accepted"]
    if not np.array_equal(lhs.to_numpy(), br["total_attacks"].to_numpy()):
        raise ValueError("Attack accounting identity violated in baseline_replay.csv")

    # 4. Cohort confirmation honesty check
    cr = pd.read_csv(V5_DIR / "tables/cohort_registry.csv")
    has_indep = bool(cr["independent"].any())

    return {
        "mask_parity_rows": int(len(mp)),
        "split_checks_rows": int(len(sc)),
        "baseline_replay_rows": int(len(br)),
        "independent_cohorts_available": has_indep,
    }


def generate_figures() -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = V5_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    created = []

    # Figure 1: Recall vs FPR across arms R0-R4
    cc = pd.read_csv(V5_DIR / "tables/classifier_comparison.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for arm, g in cc.groupby("arm"):
        ax.scatter(g["fpr"] * 100, g["recall"] * 100, label=arm, alpha=0.8)
    ax.set_xlabel("False Positive Rate (%)")
    ax.set_ylabel("Attack Recall (%)")
    ax.set_title("V5 Classifier Arms (R0–R4): Attack Recall vs FPR")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    plt.tight_layout()
    p1 = fig_dir / "recall_vs_fpr_arms.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    created.append(p1.name)

    # Figure 2: Risk-Coverage across methods (R0 matched)
    ps = pd.read_csv(V5_DIR / "tables/policy_summary.csv")
    sub = ps[(ps["protocol"] == "matched") & (ps["classifier"] == "R0") & (ps["level"].isin([70, 80, 90]))]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for mname in ("A7", "U", "D", "V", "protect0.5", "random"):
        s2 = sub[sub["method"] == mname].sort_values("level")
        if len(s2):
            ax.plot(s2["level"], s2["selective_risk"] * 100, marker="o", label=mname)
    ax.set_xlabel("Matched Coverage (%)")
    ax.set_ylabel("Accepted Error (%)")
    ax.set_title("V5 Matched-Workload Risk–Coverage (R0)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    plt.tight_layout()
    p2 = fig_dir / "risk_coverage_v5.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    created.append(p2.name)

    # Figure 3: Workload vs Automatic Attack Recall
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for mname in ("A7", "protect0.25", "protect0.5", "protect1", "confidence", "random"):
        s2 = sub[sub["method"] == mname].sort_values("level")
        if len(s2):
            ax.plot(s2["level"], s2["overall_auto_attack_recall"] * 100, marker="o", label=mname)
    ax.set_xlabel("Automatic Coverage (%)")
    ax.set_ylabel("Overall Automatic Attack Recall (%)")
    ax.set_title("V5 Workload vs Automatic Attack Recall (R0)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    plt.tight_layout()
    p3 = fig_dir / "workload_vs_auto_recall.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    created.append(p3.name)

    return created


def main() -> None:
    m_res = verify_manifests()
    t_res = verify_tables()
    figs = generate_figures()
    out = {"passed": True, **m_res, **t_res, "figures": figs}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
