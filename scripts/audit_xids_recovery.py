"""Audit for the recovery study: locks, data lineage and environment. Reads no holdout label.

    python scripts/audit_xids_recovery.py                  # writes results/xids/recovery_v1/manifests/*.json
    python scripts/audit_xids_recovery.py --verify-locks   # only checks the hashes of all locked files
"""
import json
import os
import platform
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

from src.utils.label_vault import file_sha256  # noqa: E402

LOCKS = [ROOT / "results/xids" / p for p in ("lock.json", "gaps/lock.json", "fewshot/lock.json", "final/lock.json", "completion/lock.json")]
OUT = ROOT / "results/xids/recovery_v1/manifests"


def verify():
    """(locked entries, files whose hash changed)."""
    items = [(ROOT / p, h) for lock in LOCKS for p, h in json.loads(lock.read_text())["outputs"].items()]
    return len(items), [str(p) for p, h in items if not p.exists() or file_sha256(p) != h]


def lineage():
    from src.xids.final import dev_labels, groups, is_holdout
    from src.xids.recovery.partitions import PARTS, mask
    out = {}
    for name in ("cic", "unsw"):
        audit = json.loads((ROOT / f"results/xids/data/{name}_audit.json").read_text())
        g, y = groups(name), dev_labels(name)
        cover = sum(mask(name, p).astype(int) for p in PARTS) + is_holdout(name)
        assert (cover == 1).all()
        parts = {p: dict(rows=int(mask(name, p).sum()), groups=int(len(np.unique(g[mask(name, p)]))), attack_share=round(float(y[mask(name, p)].mean()), 4)) for p in PARTS}
        shared = max(len(np.intersect1d(g[mask(name, a)], g[mask(name, b)])) for a, b in (("outer", "inner"), ("outer", "adapt"), ("inner", "adapt")))
        out[name] = dict(raw_rows=audit["rows"], comparable_rows=len(g), holdout_rows=int(is_holdout(name).sum()), holdout_labels="opened by the final and completion studies",
                         other_protocol_rows=audit["other_protocol_rows"], groups_shared_between_parts=shared, **parts)
    return dict(datasets=out, confirmation="CONFIRMATION_BLOCKED", reason="All 20% holdout groups belong to studies whose labels were opened. The flows left out of the prepared data are other protocols, "
                "for which byte counts are not comparable, and extra copies of flows already in it. Neither is an independent test set.")


if __name__ == "__main__":
    n, bad = verify()
    print(f"{n} locked entries, {len(bad)} changed", *bad)
    if "--verify-locks" not in sys.argv:
        OUT.mkdir(parents=True, exist_ok=True)
        git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        (OUT / "data_lineage.json").write_text(json.dumps(lineage(), indent=1), encoding="utf-8")
        env = dict(commit=git("rev-parse", "HEAD"), changed_files=git("status", "--short", "-uno").splitlines(), python=platform.python_version(), cores=os.cpu_count(), gpu="none used",
                   free_disk_gb=round(shutil.disk_usage(ROOT).free / 1e9), locked_entries=n, locked_changed=bad,
                   packages={p: version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "xgboost", "torch")})
        (OUT / "environment.json").write_text(json.dumps(env, indent=1), encoding="utf-8")
        print(json.dumps(lineage()["datasets"], indent=1))
    sys.exit(bool(bad))
