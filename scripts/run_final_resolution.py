"""Unified Final Resolution Orchestrator (Steps 11-14)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_gap1_final import run_gap1
from scripts.run_gap2_final import run_gap2
from scripts.run_gap3_final import run_gap3
from scripts.run_gap4_final import run_gap4
from scripts.run_gap5_final import run_gap5
from scripts.run_gap6_final import run_gap6
from scripts.run_gap7_final import run_gap7
from scripts.run_gap8_final import run_gap8

OUT = ROOT / "results" / "final_resolution"
CKPT = OUT / "manifests" / "checkpoint.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Final Resolution Pipeline")
    parser.add_argument("--all", action="store_true", help="Run all 8 gap modules.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 42])
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint.")
    args = parser.parse_args()
    if not args.all:
        parser.print_help()
        return

    for d in ["manifests", "final_report"]:
        (OUT / d).mkdir(parents=True, exist_ok=True)

    state = {}
    if args.resume and CKPT.exists():
        state = json.loads(CKPT.read_text(encoding="utf-8"))

    runners = [
        ("gap8", lambda: run_gap8()),
        ("gap1", lambda: run_gap1(args.seeds)),
        ("gap2", lambda: run_gap2(args.seeds)),
        ("gap3", lambda: run_gap3(args.seeds)),
        ("gap4", lambda: run_gap4(args.seeds)),
        ("gap5", lambda: run_gap5(args.seeds)),
        ("gap6", lambda: run_gap6(args.seeds)),
        ("gap7", lambda: run_gap7()),
    ]
    rows = []
    for k, fn in runners:
        if k not in state:
            state[k] = fn()
            CKPT.write_text(json.dumps(state, indent=2), encoding="utf-8")
        rows.append(state[k])

    df = pd.DataFrame(rows).sort_values("gap")
    df.to_csv(OUT / "final_report" / "FINAL_GAP_COMPLETION_MATRIX.csv", index=False)

    lines = [
        "# QACS-IDS — Final Scientific Resolution Report",
        "",
        f"- Seeds evaluated: `{args.seeds}`",
        "- Original datasets: `CIC-IDS2017`, `UNSW-NB15`, `ToN-IoT`",
        "",
        "| Gap | Name | Status | Key Metric |",
        "|---|---|---|---|",
    ]
    for _, r in df.iterrows():
        lines.append(f"| {r['gap']} | {r['name']} | `{r['status']}` | {r['metric']} |")
    (OUT / "final_report" / "FINAL_SCIENTIFIC_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "manifests" / "FINAL_EXPERIMENT_MANIFEST.json").write_text(
        json.dumps({"seeds": args.seeds, "gaps_evaluated": len(rows)}, indent=2), encoding="utf-8"
    )
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
