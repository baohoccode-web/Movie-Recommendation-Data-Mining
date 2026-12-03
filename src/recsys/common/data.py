"""R2: Data ingestion, QC, chronological splitting, manifest and EDA summary.

Implements the dataset and splitting contracts defined in ``docs/02_dataset.md``
and ``docs/03_analysis_protocol.md`` (v1.0).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import shutil
import ssl
import subprocess
from tempfile import TemporaryDirectory
from typing import Any
import urllib.request
import zipfile

import numpy as np
import pandas as pd
import yaml

NO_GENRES_LABEL = "(no genres listed)"
REQUIRED_MOVIES_COLS = ("movieId", "title", "genres")
REQUIRED_RATINGS_COLS = ("userId", "movieId", "rating", "timestamp")
RAW_CSV_NAMES = ("movies.csv", "ratings.csv")
PROCESSED_CSV_NAMES = ("movies", "train", "validation", "test")


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load YAML configuration from ``config_path``."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, Mapping):
        raise ValueError(f"Expected mapping in config file: {path}")
    return dict(data)


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Return the lowercase SHA-256 hex digest for a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_path(path_value: str | Path, root_dir: Path) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else root_dir / path


def _get_git_provenance(root_dir: Path) -> tuple[str | None, bool | None]:
    try:
        options = {"cwd": root_dir, "capture_output": True, "text": True, "check": True}
        commit = subprocess.run(["git", "rev-parse", "HEAD"], **options).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"], **options
        ).stdout
        return commit, bool(dirty)
    except (OSError, subprocess.SubprocessError):
        return None, None


def _is_positive_int_series(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.notna() & np.isfinite(numeric) & (numeric > 0) & (np.floor(numeric) == numeric)


def _is_non_negative_int_series(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.notna() & np.isfinite(numeric) & (numeric >= 0) & (np.floor(numeric) == numeric)


def _is_valid_rating_series(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    half_steps = numeric * 2.0
    return (
        numeric.notna()
        & np.isfinite(numeric)
        & (numeric >= 0.5)
        & (numeric <= 5.0)
        & (np.floor(half_steps) == half_steps)
    )


def _build_ssl_context() -> ssl.SSLContext:
    # Windows Python installs without a configured OpenSSL CA path fail TLS
    # verification in urllib unless certifi's CA bundle is supplied explicitly.
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _download_file(url: str, dest: Path, timeout: int = 60) -> None:
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(
            url, context=_build_ssl_context(), timeout=timeout
        ) as response, tmp_path.open("wb") as out_file:
            shutil.copyfileobj(response, out_file)
        tmp_path.replace(dest)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _read_movielens_zip(
    zip_path: Path, expected_sha256: str | None
) -> tuple[str, dict[str, bytes]]:
    # Check and open the same byte snapshot, even if the cached ZIP is replaced.
    zip_bytes = zip_path.read_bytes()
    zip_sha256 = hashlib.sha256(zip_bytes).hexdigest()
    if expected_sha256 is not None and zip_sha256 != expected_sha256.lower():
        raise ValueError(
            f"SHA-256 mismatch for {zip_path}: got {zip_sha256}, expected "
            f"{expected_sha256}. Obtain the correct archive or use --force-download."
        )

    with zipfile.ZipFile(BytesIO(zip_bytes)) as archive:
        files = {}
        for name in RAW_CSV_NAMES:
            members = [
                member
                for member in archive.infolist()
                if not member.is_dir() and PurePosixPath(member.filename).name == name
            ]
            if len(members) != 1:
                raise ValueError(f"Expected exactly one {name} in {zip_path}")
            # Write only the two fixed output names, never archive member paths.
            files[name] = archive.read(members[0])
    return zip_sha256, files


def _prepare_movielens_source(
    url: str,
    raw_dir: str | Path,
    expected_sha256: str | None,
    force_download: bool,
    allow_download: bool,
) -> tuple[dict[str, Any], dict[str, bytes]]:
    raw_path = Path(raw_dir)
    zip_path = raw_path.parent / f"{raw_path.name}.zip"
    zip_sha256 = None
    if force_download and not allow_download:
        raise ValueError("force_download requires downloading to be enabled")

    have_archive = zip_path.is_file()
    have_local_csvs = all((raw_path / name).is_file() for name in RAW_CSV_NAMES)
    need_archive = expected_sha256 is not None or not have_local_csvs
    downloaded = allow_download and (force_download or (not have_archive and need_archive))
    if downloaded:
        if not url.startswith(("https://", "http://")):
            raise ValueError(f"Unsupported dataset URL scheme: {url}")
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=raw_path.parent) as temp_dir:
            staged_zip = Path(temp_dir) / zip_path.name
            _download_file(url, staged_zip)
            zip_sha256, files = _read_movielens_zip(staged_zip, expected_sha256)
            staged_zip.replace(zip_path)
    elif have_archive:
        zip_sha256, files = _read_movielens_zip(zip_path, expected_sha256)
    elif expected_sha256 is not None:
        raise FileNotFoundError(
            f"Missing required ZIP archive {zip_path} for SHA-256 verification. "
            "Run with downloading enabled or put a verified archive at that path."
        )
    else:
        # An explicitly unpinned configuration can load standalone local fixtures.
        files = {name: (raw_path / name).read_bytes() for name in RAW_CSV_NAMES}

    if zip_sha256 is not None:
        for name, contents in files.items():
            target = raw_path / name
            if target.is_file() and target.read_bytes() == contents:
                continue
            if not allow_download:
                raise ValueError(
                    f"Missing or modified raw CSV {target}; it must match {zip_path}. "
                    "Run with downloading enabled to restore the CSV from the verified ZIP."
                )
            raw_path.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=raw_path) as temp_dir:
                staged_csv = Path(temp_dir) / name
                staged_csv.write_bytes(contents)
                staged_csv.replace(target)

    return {
        "raw_dir": str(raw_path),
        "zip_path": str(zip_path) if zip_sha256 is not None else None,
        "zip_sha256": zip_sha256,
        "downloaded": downloaded,
        "downloaded_at_utc": (
            datetime.fromtimestamp(zip_path.stat().st_mtime, tz=timezone.utc).isoformat()
            if zip_sha256 is not None else None
        ),
    }, files


def download_movielens(
    url: str,
    raw_dir: str | Path,
    expected_sha256: str | None = None,
    force_download: bool = False,
) -> dict[str, Any]:
    """Obtain a valid MovieLens archive and restore required CSVs when needed."""
    info, _ = _prepare_movielens_source(
        url, raw_dir, expected_sha256, force_download, allow_download=True
    )
    return info


def clean_movies(movies_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Validate and clean ``movies.csv`` according to ``docs/02_dataset.md``."""
    missing_cols = [col for col in REQUIRED_MOVIES_COLS if col not in movies_df.columns]
    if missing_cols:
        raise ValueError(f"movies.csv missing required columns: {missing_cols}")

    df = movies_df.loc[:, list(REQUIRED_MOVIES_COLS)].copy()
    raw_rows = len(df)

    valid_id_mask = _is_positive_int_series(df["movieId"])
    invalid_movie_id_rows = int((~valid_id_mask).sum())
    df = df.loc[valid_id_mask].copy()
    df["movieId"] = pd.to_numeric(df["movieId"]).astype("int64")

    title_str = df["title"].astype("string").str.strip()
    valid_title_mask = title_str.notna() & (title_str != "")
    invalid_title_rows = int((~valid_title_mask).sum())
    df = df.loc[valid_title_mask].copy()
    df["title"] = title_str.loc[valid_title_mask].astype(str)

    genres_str = df["genres"].astype("string").str.strip()
    df["genres"] = genres_str.fillna(NO_GENRES_LABEL).replace("", NO_GENRES_LABEL).astype(str)

    inconsistent = df.groupby("movieId")[["title", "genres"]].nunique()
    if ((inconsistent["title"] > 1) | (inconsistent["genres"] > 1)).any():
        bad_ids = inconsistent.index[
            (inconsistent["title"] > 1) | (inconsistent["genres"] > 1)
        ].tolist()
        raise ValueError(
            f"Inconsistent duplicate movieId entries found (stop for review): {bad_ids[:10]}"
        )

    before_dedup = len(df)
    df = df.drop_duplicates(subset=["movieId"], keep="first")
    exact_duplicates_dropped = before_dedup - len(df)

    df = df.sort_values("movieId", kind="mergesort").reset_index(drop=True)
    qc_log = {
        "raw_movies_rows": raw_rows,
        "invalid_movies_movie_id_rows": invalid_movie_id_rows,
        "invalid_title_rows": invalid_title_rows,
        "exact_duplicate_movies_dropped": exact_duplicates_dropped,
        "no_genres_listed_movies": int(df["genres"].eq(NO_GENRES_LABEL).sum()),
        "cleaned_movies_rows": len(df),
    }
    return df, qc_log


def clean_ratings(
    ratings_df: pd.DataFrame, valid_movie_ids: set[int] | Sequence[int]
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Validate and clean ``ratings.csv`` according to ``docs/02_dataset.md``."""
    missing_cols = [col for col in REQUIRED_RATINGS_COLS if col not in ratings_df.columns]
    if missing_cols:
        raise ValueError(f"ratings.csv missing required columns: {missing_cols}")

    df = ratings_df.loc[:, list(REQUIRED_RATINGS_COLS)].copy()
    raw_rows = len(df)

    valid_user = _is_positive_int_series(df["userId"])
    valid_movie = _is_positive_int_series(df["movieId"])
    valid_rating = _is_valid_rating_series(df["rating"])
    valid_ts = _is_non_negative_int_series(df["timestamp"])

    invalid_user_rows = int((~valid_user).sum())
    invalid_movie_rows = int((~valid_movie).sum())
    invalid_rating_rows = int((~valid_rating).sum())
    invalid_timestamp_rows = int((~valid_ts).sum())

    valid_schema_mask = valid_user & valid_movie & valid_rating & valid_ts
    invalid_schema_rows = int((~valid_schema_mask).sum())
    df = df.loc[valid_schema_mask].copy()

    df["userId"] = pd.to_numeric(df["userId"]).astype("int64")
    df["movieId"] = pd.to_numeric(df["movieId"]).astype("int64")
    df["rating"] = pd.to_numeric(df["rating"]).astype("float64")
    df["timestamp"] = pd.to_numeric(df["timestamp"]).astype("int64")

    movie_id_set = {int(mid) for mid in valid_movie_ids}
    known_movie_mask = df["movieId"].isin(movie_id_set)
    unmatched_movie_rows = int((~known_movie_mask).sum())
    df = df.loc[known_movie_mask].copy()

    # Stop for review if identical (userId, movieId, timestamp) has conflicting ratings.
    conflict_counts = df.groupby(["userId", "movieId", "timestamp"])["rating"].nunique()
    if (conflict_counts > 1).any():
        bad_keys = conflict_counts.index[conflict_counts > 1].tolist()
        raise ValueError(
            "Conflicting ratings for identical (userId, movieId, timestamp): "
            f"{bad_keys[:10]}"
        )

    before_dedup = len(df)
    df = df.sort_values(
        ["userId", "movieId", "timestamp"], kind="mergesort"
    ).drop_duplicates(subset=["userId", "movieId"], keep="last")
    duplicate_pair_rows_dropped = before_dedup - len(df)

    df = df.sort_values(
        ["userId", "timestamp", "movieId"], kind="mergesort"
    ).reset_index(drop=True)

    qc_log = {
        "raw_ratings_rows": raw_rows,
        "invalid_schema_rows": invalid_schema_rows,
        "invalid_user_id_rows": invalid_user_rows,
        "invalid_ratings_movie_id_rows": invalid_movie_rows,
        "invalid_rating_rows": invalid_rating_rows,
        "invalid_timestamp_rows": invalid_timestamp_rows,
        "unmatched_movie_rows": unmatched_movie_rows,
        "duplicate_user_movie_dropped": duplicate_pair_rows_dropped,
        "cleaned_ratings_rows": len(df),
    }
    return df, qc_log


def split_per_user_chronological(
    ratings_df: pd.DataFrame,
    min_ratings_per_user: int = 3,
    train_fraction: float | str = 0.70,
    validation_end_fraction: float | str = 0.85,
    sort_keys: Sequence[str] = ("timestamp", "movieId"),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Split cleaned ratings per user chronologically into train/validation/test."""
    train_ratio = Fraction(str(train_fraction))
    validation_ratio = Fraction(str(validation_end_fraction))
    if not (0 < train_ratio < validation_ratio < 1):
        raise ValueError(
            "Fractions must satisfy 0 < train_fraction < validation_end_fraction < 1"
        )
    if min_ratings_per_user < 1:
        raise ValueError("min_ratings_per_user must be >= 1")

    user_counts = ratings_df["userId"].value_counts()
    kept_users = user_counts.index[user_counts >= min_ratings_per_user]
    kept_mask = ratings_df["userId"].isin(kept_users)

    dropped_users_count = int((user_counts < min_ratings_per_user).sum())
    dropped_rows_count = int((~kept_mask).sum())

    filtered = ratings_df.loc[kept_mask].copy()
    order_cols = ["userId", *list(sort_keys)]
    filtered = filtered.sort_values(order_cols, kind="mergesort").reset_index(drop=True)

    within_pos = filtered.groupby("userId", sort=False).cumcount().to_numpy()

    def cutoff(ratio: Fraction) -> np.ndarray:
        by_user = user_counts.loc[kept_users].map(
            lambda size: int(size) * ratio.numerator // ratio.denominator
        )
        return filtered["userId"].map(by_user).to_numpy()

    train_end = cutoff(train_ratio)
    val_end = cutoff(validation_ratio)

    train_mask = within_pos < train_end
    val_mask = (within_pos >= train_end) & (within_pos < val_end)
    test_mask = within_pos >= val_end

    train_df = filtered.loc[train_mask].reset_index(drop=True)
    val_df = filtered.loc[val_mask].reset_index(drop=True)
    test_df = filtered.loc[test_mask].reset_index(drop=True)

    _verify_no_split_overlap(train_df, val_df, test_df)

    split_log = {
        "min_ratings_per_user": int(min_ratings_per_user),
        "dropped_users_below_min_ratings": dropped_users_count,
        "dropped_rows_below_min_ratings": dropped_rows_count,
        "retained_users": int(filtered["userId"].nunique()),
        "retained_items": int(filtered["movieId"].nunique()),
        "train_rows": len(train_df),
        "validation_rows": len(val_df),
        "test_rows": len(test_df),
    }
    return train_df, val_df, test_df, split_log


def _verify_no_split_overlap(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame
) -> None:
    def _pairs(frame: pd.DataFrame) -> set[tuple[int, int]]:
        return set(zip(frame["userId"].tolist(), frame["movieId"].tolist()))

    train_pairs = _pairs(train_df)
    val_pairs = _pairs(val_df)
    test_pairs = _pairs(test_df)

    if (train_pairs & val_pairs) or (train_pairs & test_pairs) or (val_pairs & test_pairs):
        raise AssertionError("Detected overlapping (userId, movieId) pairs across splits.")


def _series_distribution_stats(series: pd.Series) -> dict[str, float | int]:
    if series.empty:
        return {"min": 0, "median": 0.0, "mean": 0.0, "max": 0}
    return {
        "min": int(series.min()),
        "median": float(series.median()),
        "mean": round(float(series.mean()), 4),
        "max": int(series.max()),
    }


def build_data_summary(
    movies_df: pd.DataFrame,
    cleaned_ratings_df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    qc_log: Mapping[str, Any],
    split_log: Mapping[str, Any],
    dataset_version: str,
    protocol_version: str,
) -> dict[str, Any]:
    """Build ``results/data_summary.json`` payload (post-cleaning + train-only EDA)."""
    train_users = int(train_df["userId"].nunique())
    train_items = int(train_df["movieId"].nunique())
    train_rows = len(train_df)
    matrix_cells = train_users * train_items
    train_sparsity = (
        round(1.0 - (train_rows / matrix_cells), 6) if matrix_cells > 0 else 1.0
    )

    rating_dist = {
        str(float(rating)): int(count)
        for rating, count in train_df["rating"].value_counts().sort_index().items()
    }
    user_counts = train_df.groupby("userId")["movieId"].size()
    item_counts = train_df.groupby("movieId")["userId"].size()

    return {
        "dataset_version": dataset_version,
        "protocol_version": protocol_version,
        "scope": "post_cleaning_summary_with_train_eda",
        "n_users": int(cleaned_ratings_df["userId"].nunique()),
        "n_movies": int(len(movies_df)),
        "n_rated_movies": int(cleaned_ratings_df["movieId"].nunique()),
        "n_ratings": int(len(cleaned_ratings_df)),
        "split_counts": {
            "train": len(train_df),
            "validation": len(val_df),
            "test": len(test_df),
        },
        "qc_summary": dict(qc_log),
        "split_summary": dict(split_log),
        "train_eda": {
            "scope": "train_only",
            "n_users": train_users,
            "n_items": train_items,
            "n_ratings": train_rows,
            "sparsity": train_sparsity,
            "rating_distribution": rating_dist,
            "ratings_per_user": _series_distribution_stats(user_counts),
            "ratings_per_item": _series_distribution_stats(item_counts),
            "no_genres_listed_movies": int(
                movies_df.loc[movies_df["movieId"].isin(item_counts.index), "genres"]
                .eq(NO_GENRES_LABEL)
                .sum()
            ),
        },
    }


def prepare_dataset(
    config_path: str | Path,
    download: bool = True,
    force_download: bool = False,
    root_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run full data preparation pipeline and return the generated manifest."""
    cfg_path = Path(config_path).resolve()
    repo_root = (
        Path(root_dir).resolve()
        if root_dir is not None
        else Path(__file__).resolve().parents[3]
    )
    config = load_config(cfg_path)

    paths_cfg = config["paths"]
    dataset_cfg = config["dataset"]
    split_cfg = config["split"]

    raw_dir = _resolve_path(paths_cfg["raw"], repo_root)
    processed_dir = _resolve_path(paths_cfg["processed"], repo_root)
    results_dir = _resolve_path(paths_cfg["results"], repo_root)
    download_info, raw_files = _prepare_movielens_source(
        dataset_cfg["url"], raw_dir, dataset_cfg.get("sha256"), force_download, download
    )
    raw_movies_df = pd.read_csv(BytesIO(raw_files["movies.csv"]))
    raw_ratings_df = pd.read_csv(BytesIO(raw_files["ratings.csv"]))

    cleaned_movies_df, movies_qc = clean_movies(raw_movies_df)
    valid_movie_ids = set(cleaned_movies_df["movieId"].tolist())
    cleaned_ratings_df, ratings_qc = clean_ratings(raw_ratings_df, valid_movie_ids)

    train_df, val_df, test_df, split_log = split_per_user_chronological(
        cleaned_ratings_df,
        min_ratings_per_user=int(dataset_cfg["min_ratings_per_user"]),
        train_fraction=split_cfg["train_fraction"],
        validation_end_fraction=split_cfg["validation_end_fraction"],
        sort_keys=tuple(split_cfg["sort_keys"]),
    )

    qc_log = {**movies_qc, **ratings_qc}
    data_summary = build_data_summary(
        movies_df=cleaned_movies_df,
        cleaned_ratings_df=cleaned_ratings_df,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        qc_log=qc_log,
        split_log=split_log,
        dataset_version=str(dataset_cfg["version"]),
        protocol_version=str(config["protocol_version"]),
    )
    processed_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    git_commit, git_worktree_dirty = _get_git_provenance(repo_root)
    with (
        TemporaryDirectory(dir=processed_dir) as processed_temp,
        TemporaryDirectory(dir=results_dir) as results_temp,
    ):
        staged_paths = [Path(processed_temp) / f"{name}.csv" for name in PROCESSED_CSV_NAMES]
        for frame, path in zip((cleaned_movies_df, train_df, val_df, test_df), staged_paths):
            frame.to_csv(path, index=False, lineterminator="\n")

        summary_path = Path(results_temp) / "data_summary.json"
        _write_json(summary_path, data_summary)

        manifest = {
            "dataset_name": dataset_cfg["name"],
            "dataset_version": str(dataset_cfg["version"]),
            "protocol_version": str(config["protocol_version"]),
            "source_url": dataset_cfg["url"],
            "downloaded_at_utc": download_info["downloaded_at_utc"],
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": git_commit,
            "git_worktree_dirty": git_worktree_dirty,
            "hashes": {
                "zip_sha256": download_info["zip_sha256"],
                "raw_movies_sha256": hashlib.sha256(raw_files["movies.csv"]).hexdigest(),
                "raw_ratings_sha256": hashlib.sha256(raw_files["ratings.csv"]).hexdigest(),
                **{f"{path.stem}_csv_sha256": sha256_file(path) for path in staged_paths},
                "data_summary_json_sha256": sha256_file(summary_path),
            },
            "counts": {
                "raw_movies_rows": movies_qc["raw_movies_rows"],
                "raw_ratings_rows": ratings_qc["raw_ratings_rows"],
                "cleaned_movies_rows": movies_qc["cleaned_movies_rows"],
                "cleaned_ratings_rows": ratings_qc["cleaned_ratings_rows"],
                "cleaned_users": int(cleaned_ratings_df["userId"].nunique()),
                "cleaned_rated_movies": int(cleaned_ratings_df["movieId"].nunique()),
                "split_users": split_log["retained_users"],
                "split_items": split_log["retained_items"],
                "train_rows": len(train_df),
                "validation_rows": len(val_df),
                "test_rows": len(test_df),
            },
            "qc_log": qc_log,
            "split_log": split_log,
        }

        manifest_path = Path(processed_temp) / "manifest.json"
        _write_json(manifest_path, manifest)
        for path in staged_paths:
            path.replace(processed_dir / path.name)
        summary_path.replace(results_dir / summary_path.name)
        manifest_path.replace(processed_dir / manifest_path.name)

    return manifest


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def _read_manifest(processed_dir: Path) -> dict[str, Any]:
    with (processed_dir / "manifest.json").open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("hashes"), dict):
        raise ValueError(f"Missing or invalid hashes in {processed_dir / 'manifest.json'}")
    return manifest


def _verified_artifact_bytes(path: Path, hashes: Mapping[str, Any], key: str) -> bytes:
    expected = hashes.get(key)
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError(f"Missing or invalid manifest SHA-256 ({key}) for {path}")
    contents = path.read_bytes()
    actual = hashlib.sha256(contents).hexdigest()
    if actual != expected.lower():
        raise ValueError(f"SHA-256 mismatch for {path}: got {actual}, expected {expected}")
    return contents


def verify_processed_artifacts(
    processed_dir: str | Path, *, summary_path: str | Path | None = None
) -> dict[str, Any]:
    """Verify all four CSVs and, when provided, the summary against the manifest."""
    base = Path(processed_dir)
    manifest = _read_manifest(base)
    for name in PROCESSED_CSV_NAMES:
        _verified_artifact_bytes(base / f"{name}.csv", manifest["hashes"], f"{name}_csv_sha256")
    if summary_path is not None:
        _verified_artifact_bytes(Path(summary_path), manifest["hashes"], "data_summary_json_sha256")
    return manifest


def load_processed_splits(
    processed_dir: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load the four CSVs after verifying their bytes against the manifest."""
    base = Path(processed_dir)
    manifest = _read_manifest(base)

    def load_csv(name: str) -> pd.DataFrame:
        contents = _verified_artifact_bytes(
            base / f"{name}.csv", manifest["hashes"], f"{name}_csv_sha256"
        )
        return pd.read_csv(BytesIO(contents))

    return (
        load_csv("movies"), load_csv("train"), load_csv("validation"), load_csv("test"), manifest
    )
