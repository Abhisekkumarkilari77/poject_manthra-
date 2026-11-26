"""CLI entrypoint for archive verification and bounded dataset quality checks."""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.data.ingestion import audit_archive, dataset_source_exists, load_dataset
from src.data.validation import plot_class_distribution, run_quality_checks
from src.utils.io import load_yaml


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Audit configured dataset archives and stream bounded quality samples."
    )
    ap.add_argument("--config", default="configs/dataset_config.yaml")
    ap.add_argument("--all", action="store_true", help="Verify all configured datasets")
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument(
        "--max-rows",
        type=int,
        default=200_000,
        help="Maximum in-memory quality sample per dataset (default: 200000).",
    )
    ap.add_argument(
        "--archive-only",
        action="store_true",
        help="Inspect archive integrity and members without reading CSV data.",
    )
    ap.add_argument(
        "--skip-sha256",
        action="store_true",
        help="Skip streaming SHA-256 checksums for faster archive checks.",
    )
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    targets = (
        list(cfg["datasets"])
        if args.all or not args.datasets
        else args.datasets
    )
    unknown = sorted(set(targets) - set(cfg["datasets"]))
    if unknown:
        ap.error(f"Unknown dataset keys: {', '.join(unknown)}")
    if args.max_rows < 1:
        ap.error("--max-rows must be a positive integer.")

    audit_root = Path(cfg.get("dataset_audit_root", "results/dataset_audit"))
    audit_root.mkdir(parents=True, exist_ok=True)
    archive_reports = {}
    failed_archives = []

    for ds in targets:
        info = cfg["datasets"][ds]
        ds_dir = Path(info["dir"])
        patterns = list(
            dict.fromkeys(
                pattern
                for key in (
                    "archive_members",
                    "source_archive_members",
                    "target_archive_members",
                )
                for pattern in info.get(key, [])
            )
        )
        archive_report = audit_archive(
            ds_dir,
            members=patterns,
            compute_sha256=not args.skip_sha256,
        )
        archive_reports[ds] = {
            "dataset": info["name"],
            "source_url": info.get("source_url"),
            "version": info.get("version"),
            "archive_patterns": patterns,
            **archive_report,
        }

        if archive_report["status"] != "valid":
            failed_archives.append(ds)
            print(
                f"[BLOCKED] {ds}: archive status={archive_report['status']}; "
                f"{archive_report.get('error') or archive_report['integrity_check']}"
            )
            continue

        print(
            f"[OK] {ds}: archive status=valid, "
            f"selected CSV members={len(archive_report['selected_csv_members'])}, "
            f"integrity={archive_report['integrity_check']}"
        )
        if args.archive_only:
            continue
        if not dataset_source_exists(ds_dir):
            continue

        df = load_dataset(
            ds_dir,
            max_rows=args.max_rows,
            members=patterns or None,
        )
        rep = run_quality_checks(
            df, info["label_col"], ds, cfg["quality_reports_root"]
        )
        plot_class_distribution(df, info["label_col"], ds)
        print(
            f"[OK] {ds}: sampled_shape={rep['shape']}, "
            f"rows_scanned={sum(rep['rows_scanned_by_member'].values())}, "
            f"audit_scope={rep['audit_scope']}"
        )

    archive_report_path = audit_root / "archive_integrity.json"
    with archive_report_path.open("w", encoding="utf-8") as file:
        json.dump(archive_reports, file, indent=2)
    csv_report = [
        {
            "dataset_key": ds,
            "dataset": report["dataset"],
            "archive": report["archive"],
            "bytes": report["bytes"],
            "format": report["format"],
            "status": report["status"],
            "integrity_check": report["integrity_check"],
            "member_count": report["member_count"],
            "csv_member_count": len(report["csv_members"]),
            "selected_csv_member_count": len(report["selected_csv_members"]),
            "sha256": report["sha256"],
            "error": report["error"],
        }
        for ds, report in archive_reports.items()
    ]
    pd.DataFrame(csv_report).to_csv(audit_root / "archive_integrity.csv", index=False)

    manifest_path = Path(cfg["manifest_path"])
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(archive_reports, indent=2), encoding="utf-8")
    print(f"Archive report saved to {archive_report_path}")
    print(f"Dataset manifest saved to {manifest_path}")
    if failed_archives:
        print(f"Blocked datasets: {', '.join(failed_archives)}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
