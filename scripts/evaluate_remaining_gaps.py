from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.remaining_gap_gate import evaluate_remaining_gaps

TABLES = ROOT / "results" / "tables"


def optional_table(name: str) -> pd.DataFrame | None:
    path = TABLES / name
    if not path.is_file():
        return None
    return pd.read_csv(path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the scientific completion gates for Gaps 2-5."
    )
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "remaining_gaps.yaml"),
    )
    parser.add_argument(
        "--output",
        default=str(ROOT / "results" / "reports" / "remaining_gaps_status.json"),
    )
    args = parser.parse_args()

    status = evaluate_remaining_gaps(
        risk_rows=optional_table("risk_evidence.csv"),
        policy_rows=optional_table("selective_results.csv"),
        quality_rows=optional_table("robustness_quality.csv"),
        pair_rows=optional_table("shap_pair_counts.csv"),
        reliability_rows=optional_table("shap_reliability.csv"),
        config_path=args.config,
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(status.to_dict(orient="records"), indent=2),
        encoding="utf-8",
    )
    status.to_csv(output.with_suffix(".csv"), index=False)
    print(status.to_string(index=False))
    print(f"\nStatus JSON: {output}")
    print(f"Status CSV: {output.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
