"""Run from the repository root with python -B results/v4/reassessment/run.py --stage all."""
import argparse
from common import MAN, OUT, load, sha, require


def main():
    stages = ("inventory", "gap1", "gap2", "gap3", "verify")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=(*stages, "all"), default="all")
    arg = parser.parse_args()
    for stage in stages if arg.stage == "all" else [arg.stage]:
        print("Starting", stage, flush=True)
        if stage != "inventory":
            require(
                sha(OUT / "protocol.yaml") == load(MAN / "inputs.json")["protocol"],
                "Protocol changed, rerun inventory",
            )
        if stage == "inventory":
            from inventory import run
        elif stage == "gap1":
            from gap1_transfer import run
        elif stage == "gap2":
            from gap2_fusion import run
        elif stage == "gap3":
            from gap3_selection import run
        else:
            from verify import run
        run()
        print("Completed", stage, flush=True)


if __name__ == "__main__":
    main()
