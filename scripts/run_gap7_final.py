"""Gap 7: Data leakage prevention audit verification."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "final_resolution" / "gap7"


def run_gap7() -> dict[str, object]:
    OUT.mkdir(parents=True, exist_ok=True)
    audit_dir = ROOT / "results/replacement_classifier/step2-step3-full-20261220/leakage_audits"
    files = sorted(audit_dir.glob("*.json")) if audit_dir.exists() else []
    passed = 0
    violations = 0
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        v = d.get("violations", [])
        n_v = len(v) if isinstance(v, list) else int(v)
        violations += n_v
        if bool(d.get("passed", False)) and n_v == 0:
            passed += 1
    payload = {"audit_files": len(files), "passed": passed, "violations": violations, "status": "passed" if files and passed == len(files) and violations == 0 else "not_supported"}
    (OUT / "FINAL_LEAKAGE_AUDIT.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {"gap": 7, "name": "Data leakage prevention", "status": payload["status"], "metric": f"audits={passed}/{len(files)}, violations={violations}"}


if __name__ == "__main__":
    print(run_gap7())
