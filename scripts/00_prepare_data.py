"""R2 — Prepare data, QC, chronological split, manifest and EDA summary."""

from __future__ import annotations

import argparse
from _bootstrap import ROOT
from recsys.common.data import load_config, prepare_dataset, verify_processed_artifacts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download, clean, split MovieLens dataset and emit manifest + summary."
    )
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs/config.yaml"),
        help="Path to YAML configuration file.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--no-download",
        action="store_true",
        help="Use local files and require pinned raw CSVs to match the verified ZIP.",
    )
    mode.add_argument(
        "--force-download",
        action="store_true",
        help="Download a fresh ZIP and replace the cache after verification.",
    )
    mode.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify existing processed CSVs and the JSON summary against their manifest.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.verify_only:
        config = load_config(args.config)
        manifest = verify_processed_artifacts(
            ROOT / config["paths"]["processed"],
            summary_path=ROOT / config["paths"]["results"] / "data_summary.json",
        )
        for key, expected in (
            ("dataset_name", config["dataset"]["name"]),
            ("dataset_version", config["dataset"]["version"]),
            ("protocol_version", config["protocol_version"]),
        ):
            if manifest.get(key) != str(expected):
                raise ValueError(f"Manifest {key} does not match config: expected {expected}")
        expected_zip_hash = config["dataset"].get("sha256")
        if (
            expected_zip_hash is not None
            and manifest["hashes"].get("zip_sha256") != expected_zip_hash.lower()
        ):
            raise ValueError("Manifest ZIP SHA-256 does not match dataset.sha256 in config")
        print(f"Verified manifest hashes for {manifest['dataset_name']} ({manifest['dataset_version']})")
        return

    manifest = prepare_dataset(
        config_path=args.config,
        download=not args.no_download,
        force_download=args.force_download,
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
    print("Outputs written: four processed CSVs, manifest.json and data_summary.json")


if __name__ == "__main__":
    main()
