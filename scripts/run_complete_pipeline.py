"""Unified QACS-IDS pipeline orchestrator.

Supports:
  python -B scripts/run_complete_pipeline.py --all --resume
  python -B scripts/run_complete_pipeline.py --track a --all
  python -B scripts/run_complete_pipeline.py --track b --all
  python -B scripts/run_complete_pipeline.py --gap 5
  python -B scripts/run_complete_pipeline.py --evaluate-only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_unified_deliverables import generate_figures, generate_final_notebook
from scripts.inventory_project import build_inventory
from scripts.run_v10_complete_evaluation import (
    _eval_gap1,
    _eval_gap2,
    _eval_gap3,
    _eval_gap4,
    _eval_gap5,
    _eval_gap6,
    _eval_gap7,
    _eval_gap8,
    _load_config as _load_v9_cfg,
)

UNIFIED = ROOT / "results" / "unified"
CFG_PATH = ROOT / "configs" / "unified_experiment.yaml"
CKPT_PATH = UNIFIED / "manifests" / "unified_checkpoint.json"


def _ensure_unified_dirs() -> None:
    for d in [
        "manifests",
        "baseline",
        "datasets",
        "models",
        "predictions",
        "calibration",
        "gap1",
        "gap2",
        "gap3",
        "gap4",
        "gap5",
        "gap6",
        "gap7",
        "gap8",
        "statistics",
        "figures",
        "final_report",
    ]:
        (UNIFIED / d).mkdir(parents=True, exist_ok=True)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="QACS-IDS Unified Pipeline")
    parser.add_argument("--all", action="store_true", help="Run all unified evaluation stages.")
    parser.add_argument("--evaluate-only", action="store_true", help="Run evaluation gates only.")
    parser.add_argument("--track", choices=["a"], default="a", help="Dataset track (strictly original 3 datasets).")
    parser.add_argument("--gap", type=int, choices=list(range(1, 9)), help="Run a single gap check (1-8).")
    parser.add_argument("--resume", action="store_true", help="Resume from verified checkpoint.")
    args = parser.parse_args()

    if not (args.all or args.evaluate_only or args.gap is not None):
        parser.print_help()
        return

    _ensure_unified_dirs()
    inv_counts = build_inventory()

    unified_cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    v9_cfg, v9_sha = _load_v9_cfg()
    meta = {
        "unified_config_sha256": _sha256(CFG_PATH),
        "v9_config_sha256": v9_sha,
        "code_sha256": _sha256(Path(__file__)),
        "track": args.track,
    }

    completed: dict[str, dict[str, object]] = {}
    if args.resume and CKPT_PATH.exists():
        ckpt = json.loads(CKPT_PATH.read_text(encoding="utf-8"))
        if ckpt.get("_meta") == meta:
            completed = ckpt.get("results", {})

    evaluators = {
        1: _eval_gap1,
        2: lambda: _eval_gap2(v9_cfg),
        3: lambda: _eval_gap3(v9_cfg),
        4: lambda: _eval_gap4(v9_cfg),
        5: lambda: _eval_gap5(v9_cfg),
        6: _eval_gap6,
        7: _eval_gap7,
        8: lambda: _eval_gap8(v9_cfg),
    }

    targets = [args.gap] if args.gap is not None else list(range(1, 9))
    rows = []
    for g in targets:
        key = f"gap{g}"
        if key not in completed:
            completed[key] = evaluators[g]()
            CKPT_PATH.write_text(
                json.dumps({"_meta": meta, "results": completed}, indent=2),
                encoding="utf-8",
            )
        rows.append(completed[key])

    df = pd.DataFrame(rows)
    df.to_csv(UNIFIED / "final_report" / "unified_scientific_status.csv", index=False)

    lines = [
        f"# {unified_cfg['experiment']['name']} — Final Status Report",
        "",
        f"- Inventory: `{inv_counts}`",
        f"- Track selected: `{args.track}`",
        "",
        "| Gap | Research Area | Status | Verified Metric |",
        "|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['gap']} | {r['name']} | `{r['status']}` | {r['key_metric']} |")
    (UNIFIED / "final_report" / "UNIFIED_FINAL_REPORT.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    generate_figures()
    generate_final_notebook()
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
