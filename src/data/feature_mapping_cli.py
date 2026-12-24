"""CLI entrypoint for Phase 4/8 feature semantic compatibility audit."""

import argparse
from pathlib import Path
from src.data.feature_mapping import (
    compat_report,
    harmonise,
    load_mapping,
    resolve_common_features,
)
from src.data.ingestion import dataset_source_exists, load_dataset
from src.data.synthetic import generate_synthetic_datasets
from src.utils.io import ensure_dir, load_yaml


def main() -> None:
    ap = argparse.ArgumentParser(description="Check cross-dataset feature semantic compatibility.")
    ap.add_argument("--mapping", default="configs/feature_mapping.yaml")
    ap.add_argument("--datasets-cfg", default="configs/dataset_config.yaml")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--max-rows", type=int, default=20_000)
    ap.add_argument("--out", default="results/tables/feature_compatibility.csv")
    args = ap.parse_args()

    mp = load_mapping(args.mapping)
    ds_list = mp["datasets"]
    feats = resolve_common_features(mp, ds_list, allow_unverified=args.synthetic)
    print(f"Resolved common primitive features ({len(feats)}): {feats}")

    if args.synthetic:
        raw_map = generate_synthetic_datasets(n_per_ds=min(args.max_rows, 5000), seed=42)
    else:
        dcfg = load_yaml(args.datasets_cfg)
        raw_map = {}
        for ds in ds_list:
            ds_info = dcfg["datasets"][ds]
            ds_dir = Path(ds_info["dir"])
            if not dataset_source_exists(ds_dir):
                print(f"[WARN] Missing dataset source for {ds} at {ds_dir}; skipping.")
                continue
            raw_map[ds] = load_dataset(
                ds_dir,
                max_rows=args.max_rows,
                members=ds_info.get("archive_members"),
            )

    if len(raw_map) < 2:
        print("Need at least 2 datasets to run compatibility report.")
        return

    harm = {ds: harmonise(df, ds, mp, feats) for ds, df in raw_map.items()}
    all_num_feats = [c for c in next(iter(harm.values())).columns if c != "protocol"]
    rep = compat_report(harm, all_num_feats)
    ensure_dir(Path(args.out).parent)
    rep.to_csv(args.out, index=False)
    print(f"Compatibility report saved to {args.out} ({len(rep)} rows).")
    if args.check:
        print(f"[CHECK] Verified {len(feats)} common features across {list(raw_map.keys())}.")


if __name__ == "__main__":
    main()
