"""V5 Stage CLI Runner matching V5_IMPLEMENTATION_PLAN.md."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description="QACS-IDS V5 stage runner")
    parser.add_argument(
        "--stage",
        required=True,
        choices=[
            "inventory",
            "calibration",
            "features",
            "classifiers",
            "fusion",
            "referral",
            "cohorts",
            "statistics",
            "figures",
            "verify",
        ],
    )
    parser.add_argument("--arms", nargs="*", default=None)
    parser.add_argument("--scope", default="retrospective")
    args = parser.parse_args()

    if args.stage == "verify":
        from results.v5.verify import main as verify_main
        verify_main()
    elif args.stage == "figures":
        from results.v5.verify import generate_figures
        print("Generated figures:", generate_figures())
    elif args.stage == "inventory":
        from results.v5.inventory import main as inv_main
        inv_main()
    elif args.stage == "calibration":
        from results.v5.calibration import main as cal_main
        cal_main()
    elif args.stage == "features":
        from results.v5.features import main as feat_main
        feat_main()
    elif args.stage == "classifiers":
        from results.v5.classifiers import main as cls_main
        cls_main()
    elif args.stage == "fusion":
        from results.v5.fusion import main as fus_main
        fus_main()
    elif args.stage == "referral":
        from results.v5.referral import main as ref_main
        ref_main()
    elif args.stage == "cohorts":
        from results.v5.cohorts import main as coh_main
        coh_main()
    elif args.stage == "statistics":
        from results.v5.statistics_v5 import main as stat_main
        stat_main()


if __name__ == "__main__":
    main()
