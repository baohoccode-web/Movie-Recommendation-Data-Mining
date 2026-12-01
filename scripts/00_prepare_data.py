"""R2 — Prepare data, QC, chronological split, manifest and EDA summary."""

from __future__ import annotations

import argparse
from _bootstrap import ROOT
from recsys.common.data import prepare_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download, clean, split MovieLens dataset and emit manifest + summary."
    )
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs/config.yaml"),
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Skip downloading and read existing CSVs from paths.raw.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download the dataset archive even if raw CSVs exist.",
    )
    parser.add_argument(
        "--skip-sha-check",
        action="store_true",
        help="Skip verifying dataset.sha256 even when set in config.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = prepare_dataset(
        config_path=args.config,
        download=not args.no_download,
        force_download=args.force_download,
        skip_sha_check=args.skip_sha_check,
        root_dir=ROOT,
    )
    counts = manifest["counts"]
    hashes = manifest["hashes"]
    print(f"Dataset ready: {manifest['dataset_name']} ({manifest['dataset_version']})")
    print(
        f"Movies: raw={counts['raw_movies_rows']} -> cleaned={counts['cleaned_movies_rows']} | "
        f"Ratings: raw={counts['raw_ratings_rows']} -> cleaned={counts['cleaned_ratings_rows']}"
    )
    print(
        f"Splits: train={counts['train_rows']}, validation={counts['validation_rows']}, "
        f"test={counts['test_rows']} | users={counts['split_users']}, items={counts['split_items']}"
    )
    print(f"ZIP SHA-256: {hashes['zip_sha256']}")
    print(f"Train CSV SHA-256: {hashes['train_csv_sha256']}")
    print("Outputs written: data/processed/v1/manifest.json, results/data_summary.json")


if __name__ == "__main__":
    main()
