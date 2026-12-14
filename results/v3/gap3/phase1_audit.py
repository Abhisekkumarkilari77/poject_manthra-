"""Phase 1: Independent data & cohort feasibility audit for Gap 3 V3.

Read-only with respect to protected project files and archives (streams ZIPs
without extraction). Writes audit outputs under results/v3/gap3/phase1/.
"""

import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.evaluation.replay import sealed_runs  # noqa: E402

OUT_DIR = ROOT / "results/v3/gap3/phase1"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def array_row_hashes(arr: np.ndarray) -> np.ndarray:
    """Stable 64-bit fingerprint per 6-feature row."""
    df = pd.DataFrame(np.round(arr.astype(np.float64), 6))
    return pd.util.hash_pandas_object(df, index=False).to_numpy(dtype=np.uint64)


def audit_sealed_runs():
    runs = sealed_runs(ROOT)
    rows = []
    cic_src_hashes = {}
    cic_tgt_hashes = {}
    unsw_src_hashes = {}
    unsw_tgt_hashes = {}

    for (exp, seed), m in sorted(runs.items()):
        run_dir = ROOT / m["run_directory"]
        with np.load(run_dir / "evaluation_inputs.npz", allow_pickle=False) as d:
            cols = d["columns"].tolist()
            src = d["source"]
            tgt = d["target"]
            ys = d["source_labels"]
            yt = d["target_labels"]

        src_h = array_row_hashes(src)
        tgt_h = array_row_hashes(tgt)
        src_u = set(src_h.tolist())
        tgt_u = set(tgt_h.tolist())
        overlap_groups = len(src_u & tgt_u)
        tgt_in_src_rows = int(np.isin(tgt_h, list(src_u)).sum())

        # Check 4-way split files
        proc_dir = run_dir / "processed"
        split_files = sorted(proc_dir.glob("*_4way_*_idx.npy"))
        split_counts = {}
        split_groups = {}
        all_idx = []
        for sf in split_files:
            part = sf.stem.split("_4way_")[-1].replace("_idx", "")
            idx = np.load(sf)
            split_counts[part] = int(len(idx))
            split_groups[part] = set(src_h[idx].tolist())
            all_idx.append(idx)

        idx_concat = np.concatenate(all_idx) if all_idx else np.array([], dtype=int)
        row_disjoint = len(idx_concat) == len(np.unique(idx_concat)) == len(src)
        group_sum = sum(len(v) for v in split_groups.values())
        group_disjoint = group_sum == len(src_u)

        if exp == "E1":
            cic_src_hashes[seed] = src_u
            unsw_tgt_hashes[seed] = tgt_u
        else:
            unsw_src_hashes[seed] = src_u
            cic_tgt_hashes[seed] = tgt_u

        rows.append({
            "experiment": exp,
            "seed": seed,
            "run_id": m["run_id"],
            "source_rows": int(len(src)),
            "source_unique_groups": len(src_u),
            "source_exact_dups": int(len(src) - len(src_u)),
            "source_attack_rate": float(ys.mean()),
            "target_rows": int(len(tgt)),
            "target_unique_groups": len(tgt_u),
            "target_exact_dups": int(len(tgt) - len(tgt_u)),
            "target_attack_rate": float(yt.mean()),
            "cross_split_shared_groups": overlap_groups,
            "target_rows_matching_source_group": tgt_in_src_rows,
            "split_row_disjoint": row_disjoint,
            "split_group_disjoint": group_disjoint,
            "train_rows": split_counts.get("train", 0),
            "cal_rows": split_counts.get("cal", 0),
            "sel_rows": split_counts.get("sel", 0),
            "fval_rows": split_counts.get("fval", 0),
        })

    # Check cross-seed identity within E1 and E3
    cross_seed = {
        "E1_source_identical_across_seeds": len(set.intersection(*cic_src_hashes.values())) == len(cic_src_hashes[11]),
        "E1_target_identical_across_seeds": len(set.intersection(*unsw_tgt_hashes.values())) == len(unsw_tgt_hashes[11]),
        "E3_source_identical_across_seeds": len(set.intersection(*unsw_src_hashes.values())) == len(unsw_src_hashes[11]),
        "E3_target_identical_across_seeds": len(set.intersection(*cic_tgt_hashes.values())) == len(cic_tgt_hashes[11]),
        "E1_source_vs_E3_target_cic_group_overlap": len(cic_src_hashes[11] & cic_tgt_hashes[11]),
        "E3_source_vs_E1_target_unsw_group_overlap": len(unsw_src_hashes[11] & unsw_tgt_hashes[11]),
    }
    return pd.DataFrame(rows), cross_seed, cic_src_hashes[11] | cic_tgt_hashes[11], unsw_src_hashes[11] | unsw_tgt_hashes[11]


def audit_cic_archive(used_cic_groups: set):
    """Stream CIC-IDS2017.zip CSVs and measure unused rows/groups per capture file."""
    cic_rows = []
    with zipfile.ZipFile(ROOT / "Data_sets/CIC-IDS2017.zip") as z:
        for info in z.infolist():
            if not info.filename.endswith(".csv"):
                continue
            total = 0
            unused_rows = 0
            all_g = set()
            unused_g = set()
            with z.open(info) as f:
                for chunk in pd.read_csv(f, chunksize=50000, low_memory=False):
                    chunk.columns = [c.strip() for c in chunk.columns]
                    dur = pd.to_numeric(chunk["Flow Duration"], errors="coerce") * 1e-6
                    fwd = pd.to_numeric(chunk["Total Fwd Packets"], errors="coerce")
                    bwd = pd.to_numeric(chunk["Total Backward Packets"], errors="coerce")
                    tot_p = fwd + bwd
                    rate = np.where(dur > 0, tot_p / dur, 0.0)
                    ratio = np.where(bwd > 0, fwd / bwd, fwd)
                    mat = np.column_stack([dur, fwd, bwd, tot_p, rate, ratio])
                    h = array_row_hashes(mat)
                    total += len(chunk)
                    all_g.update(h.tolist())
                    is_used = np.isin(h, list(used_cic_groups))
                    unused_rows += int((~is_used).sum())
                    unused_g.update(h[~is_used].tolist())
            cic_rows.append({
                "archive": "CIC-IDS2017.zip",
                "member": info.filename.split("/")[-1],
                "total_rows": total,
                "unique_6feat_groups": len(all_g),
                "unused_rows_vs_E1_E3": unused_rows,
                "unused_unique_groups": len(unused_g),
                "used_overlap_groups": len(all_g) - len(unused_g),
            })
    return pd.DataFrame(cic_rows)


def audit_unsw_archive(used_unsw_groups: set):
    """Stream UNSW-NB15_1..4.csv and check unused rows/groups vs training+testing sets."""
    feat_proc = subprocess.Popen(
        ["tar", "-xOf", "Data_sets/UNSW-NB15.zip", "UNSW-NB15 dataset/CSV Files/NUSW-NB15_features.csv"],
        stdout=subprocess.PIPE,
        cwd=ROOT,
    )
    feat_df = pd.read_csv(feat_proc.stdout, encoding="latin1")
    feat_proc.wait()
    col_names = [str(c).strip() for c in feat_df["Name"].tolist()]

    unsw_rows = []
    for idx in range(1, 5):
        member = f"UNSW-NB15 dataset/CSV Files/UNSW-NB15_{idx}.csv"
        proc = subprocess.Popen(
            ["tar", "-xOf", "Data_sets/UNSW-NB15.zip", member],
            stdout=subprocess.PIPE,
            cwd=ROOT,
        )
        total = 0
        unused_rows = 0
        all_g = set()
        unused_g = set()
        for chunk in pd.read_csv(proc.stdout, header=None, names=col_names, chunksize=100000, low_memory=False):
            dur = pd.to_numeric(chunk["dur"], errors="coerce")
            fwd = pd.to_numeric(chunk["Spkts"], errors="coerce")
            bwd = pd.to_numeric(chunk["Dpkts"], errors="coerce")
            tot_p = fwd + bwd
            rate = np.where(dur > 0, tot_p / dur, 0.0)
            ratio = np.where(bwd > 0, fwd / bwd, fwd)
            mat = np.column_stack([dur, fwd, bwd, tot_p, rate, ratio])
            h = array_row_hashes(mat)
            total += len(chunk)
            all_g.update(h.tolist())
            is_used = np.isin(h, list(used_unsw_groups))
            unused_rows += int((~is_used).sum())
            unused_g.update(h[~is_used].tolist())
        proc.wait()
        unsw_rows.append({
            "archive": "UNSW-NB15.zip",
            "member": member.split("/")[-1],
            "total_rows": total,
            "unique_6feat_groups": len(all_g),
            "unused_rows_vs_E1_E3": unused_rows,
            "unused_unique_groups": len(unused_g),
            "used_overlap_groups": len(all_g) - len(unused_g),
        })
    return pd.DataFrame(unsw_rows)


def main():
    runs_df, cross_seed, used_cic, used_unsw = audit_sealed_runs()
    runs_df.to_csv(OUT_DIR / "sealed_runs_audit.csv", index=False)

    cic_df = audit_cic_archive(used_cic)
    cic_df.to_csv(OUT_DIR / "cic_archive_overlap.csv", index=False)

    unsw_df = audit_unsw_archive(used_unsw)
    unsw_df.to_csv(OUT_DIR / "unsw_archive_overlap.csv", index=False)

    summary = {
        "cross_seed_identity": cross_seed,
        "cic_total_rows": int(cic_df["total_rows"].sum()),
        "cic_unused_rows_vs_E1_E3": int(cic_df["unused_rows_vs_E1_E3"].sum()),
        "unsw_raw_total_rows": int(unsw_df["total_rows"].sum()),
        "unsw_raw_unused_rows_vs_E1_E3": int(unsw_df["unused_rows_vs_E1_E3"].sum()),
        "independent_cohort_feasibility": {
            "E1_official_testing_set": "EXHAUSTED (100% of 82,332 rows evaluated in E1_s11/22/42)",
            "E3_cic_200k_sample": "EXHAUSTED (100% of 200,000 rows evaluated in E3_s11/22/42)",
            "CIC_remaining_rows": "2.6M+ rows unused, BUT drawn from the same 8 capture days already sampled in E1_source & E3_target",
            "UNSW_raw_1_4_remaining_rows": "Unused rows exist in UNSW-NB15_1..4.csv, BUT drawn from the same 2 capture sessions (22-1-2015, 17-2-2015) as training-set & testing-set",
            "verdict": "BLOCKED for truly independent capture-level H3 evaluation on existing 2 archives; disjoint-row/disjoint-group holdout cohorts CAN be constructed as a secondary non-overlapping diagnostic, NOT as independent external captures.",
        },
    }
    (OUT_DIR / "phase1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
