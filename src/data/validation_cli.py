"""CLI entrypoint for Phase 3 dataset verification & manifest generation."""

import argparse
from pathlib import Path
from src.data.ingestion import build_manifest, dataset_source_exists, load_dataset
from src.data.validation import plot_class_distribution, run_quality_checks
from src.utils.io import load_yaml


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify raw datasets and build manifest.")
    ap.add_argument("--config", default="configs/dataset_config.yaml")
    ap.add_argument("--all", action="store_true", help="Verify all configured datasets")
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--max-rows", type=int, default=None)
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    ds_meta = {}
    for key, info in cfg["datasets"].items():
        source_name = Path(info["dir"]).name
        ds_meta[source_name] = {
            "source_url": info["source_url"],
            "version": info["version"],
            "licence": info["licence"],
            "citation": info["citation"],
            "download_date": info.get("download_date", ""),
        }

    manifest = build_manifest(cfg["raw_root"], ds_meta, cfg["manifest_path"])
    print(f"Manifest saved to {cfg['manifest_path']} ({len(manifest)} dataset dirs scanned).")

    targets = list(cfg["datasets"].keys()) if args.all else (args.datasets or [])
    for ds in targets:
        info = cfg["datasets"][ds]
        ds_dir = Path(info["dir"])
        if not dataset_source_exists(ds_dir):
            print(f"[SKIP] {ds}: dataset source does not exist at {ds_dir}")
            continue
        df = load_dataset(
            ds_dir,
            max_rows=args.max_rows,
            members=info.get("archive_members"),
        )
        rep = run_quality_checks(df, info["label_col"], ds, cfg["quality_reports_root"])
        plot_class_distribution(df, info["label_col"], ds)
        print(
            f"[OK] {ds}: shape={rep['shape']}, duplicates={rep['duplicate_rows']}, "
            f"leakage_suspects={len(rep['leakage_suspects'])}"
        )


if __name__ == "__main__":
    main()
