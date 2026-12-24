"""QACS hybrid CLI. Each new fit writes a separate evidence directory."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[var] = "1"


def main(stage="pipeline", protocol=None):
    from src.hybrid.experiment import run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        default=stage,
        choices=[
            "audit",
            "feasibility",
            "train",
            "pipeline",
            "evaluate",
            "verify",
            "ablations",
        ]
        + [f"gap{i}" for i in range(2, 7)],
    )
    parser.add_argument(
        "--protocol", choices=["S", "U", "combined", "all"], default=protocol or "all"
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 42])
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Exploratory maximum rows per partition. Zero keeps all rows.",
    )
    parser.add_argument(
        "--extended", action="store_true", help="Screen all eight anchors"
    )
    parser.add_argument(
        "--fresh", action="store_true", help="Use a new timestamped directory"
    )
    parser.add_argument(
        "--all", action="store_true", help="Run all six registered directions (default)"
    )
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.limit < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Expected nonnegative limit and distinct seeds")
    base = ROOT / "results/hybrid_v1"
    fitting = args.stage in ("audit", "train", "pipeline", "feasibility", "ablations")
    if fitting:
        out = args.out or base / (
            args.stage + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        )
        if args.fresh and args.out:
            out = out / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out.mkdir(parents=True, exist_ok=False)
        print(out, flush=True)
        protocols = (
            ["S", "U", "combined"] if args.protocol == "all" else [args.protocol]
        )
        run(
            out,
            protocols,
            args.seeds,
            args.limit,
            args.extended or args.stage == "ablations",
            args.stage == "feasibility",
            args.stage == "audit",
        )
        if args.stage in ("train", "feasibility", "audit"):
            return
    elif args.out:
        out = args.out
    else:
        paths = [
            p.parent.parent
            for p in base.glob("*/reports/EXPERIMENT_MANIFEST.json")
            if not p.parent.parent.name.startswith(("audit_", "feasibility_"))
        ]
        if not paths:
            parser.error("Supply --out pointing to a completed training directory")
        out = max(paths, key=lambda p: p.stat().st_mtime)
    from src.hybrid.evaluation import evaluate, verify

    if args.stage != "verify":
        evaluate(out, args.stage)
    if not verify(out) and args.strict:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
