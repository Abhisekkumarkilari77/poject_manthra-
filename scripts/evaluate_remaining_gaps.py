from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.remaining_gap_gate import evaluate_remaining_gaps, load_remaining_gap_config

TABLES = ROOT / "results" / "tables"


def optional_table(name: str, directory=TABLES) -> pd.DataFrame | None:
    path = directory / name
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
    parser.add_argument("--replay", action="store_true", help="Recompute all frozen runs before gating")
    parser.add_argument("--tables", type=Path)
    args = parser.parse_args()
    replay_dir = TABLES / "remaining_gaps"
    directory = args.tables or (replay_dir if args.replay or replay_dir.is_dir() else TABLES)
    if args.replay:
        from src.evaluation.remaining_replay import replay
        replay(load_remaining_gap_config(args.config), directory)
    risk = optional_table("risk_evidence.csv", directory)
    config = load_remaining_gap_config(args.config)
    if (risk is not None and "method" in risk
            and "logistic_group" not in config["gap2"].get("required_methods", [])):
        risk = risk.loc[risk.method != "logistic_group"]

    status = evaluate_remaining_gaps(
        risk_rows=risk,
        policy_rows=optional_table("selective_results.csv", directory),
        quality_rows=optional_table("robustness_quality.csv", directory),
        pair_rows=optional_table("shap_pair_counts.csv", directory),
        reliability_rows=optional_table("shap_reliability.csv", directory),
        config_path=args.config,
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        status.to_json(orient="records", indent=2, double_precision=15),
        encoding="utf-8",
    )
    status.to_csv(output.with_suffix(".csv"), index=False)
    print(status.to_string(index=False))
    print(f"\nStatus JSON: {output}")
    print(f"Status CSV: {output.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
