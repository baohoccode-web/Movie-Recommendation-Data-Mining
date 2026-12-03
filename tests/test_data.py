"""R2 — Tests for data QC, chronological splitting, manifest and summary."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import zipfile

import pandas as pd
import pytest
import yaml

from recsys.common.data import (
    NO_GENRES_LABEL,
    clean_movies,
    clean_ratings,
    load_processed_splits,
    prepare_dataset,
    sha256_file,
    split_per_user_chronological,
    verify_processed_artifacts,
)


def test_clean_movies_normalizes_missing_genres_and_rejects_inconsistent_duplicates():
    movies = pd.DataFrame(
        [
            {"movieId": 1, "title": "Movie A", "genres": "Action|Comedy"},
            {"movieId": 1, "title": "Movie A", "genres": "Action|Comedy"},  # exact dup
            {"movieId": 2, "title": "Movie B", "genres": None},
            {"movieId": 2, "title": "Movie B", "genres": None},
            {"movieId": 0, "title": "Invalid ID", "genres": "Drama"},
            {"movieId": 3, "title": "   ", "genres": "Drama"},
        ]
    )
    cleaned, log = clean_movies(movies)
    assert cleaned["movieId"].tolist() == [1, 2]
    assert cleaned.loc[cleaned["movieId"] == 2, "genres"].iloc[0] == NO_GENRES_LABEL
    assert log["invalid_movies_movie_id_rows"] == 1
    assert log["invalid_title_rows"] == 1
    assert log["exact_duplicate_movies_dropped"] == 2
    assert log["no_genres_listed_movies"] == 1

    conflicting = pd.DataFrame(
        [
            {"movieId": 10, "title": "Title 1", "genres": "Action"},
            {"movieId": 10, "title": "Title 2", "genres": "Action"},
        ]
    )
    with pytest.raises(ValueError, match="Inconsistent duplicate movieId"):
        clean_movies(conflicting)


def test_clean_ratings_filters_invalid_rows_keeps_latest_and_flags_conflicts():
    ratings = pd.DataFrame(
        [
            {"userId": 1, "movieId": 1, "rating": 3.0, "timestamp": 100},
            {"userId": 1, "movieId": 1, "rating": 4.5, "timestamp": 200},  # newer wins
            {"userId": 1, "movieId": 2, "rating": 3.3, "timestamp": 150},  # bad step
            {"userId": 1, "movieId": 2, "rating": 5.5, "timestamp": 160},  # > 5.0
            {"userId": -2, "movieId": 1, "rating": 4.0, "timestamp": 170},  # bad user
            {"userId": 1, "movieId": 999, "rating": 4.0, "timestamp": 180},  # unknown movie
            {"userId": 1, "movieId": 2, "rating": 4.0, "timestamp": -5},  # bad ts
        ]
    )
    cleaned, log = clean_ratings(ratings, valid_movie_ids={1, 2})
    assert len(cleaned) == 1
    assert cleaned.iloc[0]["rating"] == pytest.approx(4.5)
    assert cleaned.iloc[0]["timestamp"] == 200
    assert log["invalid_schema_rows"] == 4
    assert log["unmatched_movie_rows"] == 1
    assert log["duplicate_user_movie_dropped"] == 1

    conflicting = pd.DataFrame(
        [
            {"userId": 1, "movieId": 1, "rating": 2.0, "timestamp": 500},
            {"userId": 1, "movieId": 1, "rating": 5.0, "timestamp": 500},
        ]
    )
    with pytest.raises(ValueError, match="Conflicting ratings"):
        clean_ratings(conflicting, valid_movie_ids={1})


def test_split_per_user_chronological_order_fractions_and_no_overlap():
    # User 1 has 10 ratings -> floor(0.7*10)=7 train, floor(0.85*10)=8 -> 1 val, 2 test
    # Tie on timestamp=200 for movieId 30 and 20 must sort movieId 20 before 30.
    rows = [
        {"userId": 1, "movieId": 30, "rating": 4.0, "timestamp": 200},
        {"userId": 1, "movieId": 20, "rating": 4.5, "timestamp": 200},
        {"userId": 1, "movieId": 10, "rating": 3.0, "timestamp": 100},
    ] + [
        {"userId": 1, "movieId": 100 + idx, "rating": 4.0, "timestamp": 300 + idx}
        for idx in range(7)
    ]
    # User 2 has only 2 ratings -> excluded (< 3)
    rows += [
        {"userId": 2, "movieId": 10, "rating": 5.0, "timestamp": 10},
        {"userId": 2, "movieId": 20, "rating": 4.0, "timestamp": 20},
    ]

    df = pd.DataFrame(rows)
    train, val, test, split_log = split_per_user_chronological(
        df,
        min_ratings_per_user=3,
        train_fraction=0.70,
        validation_end_fraction=0.85,
        sort_keys=("timestamp", "movieId"),
    )

    assert split_log["dropped_users_below_min_ratings"] == 1
    assert split_log["dropped_rows_below_min_ratings"] == 2
    assert len(train) == 7
    assert len(val) == 1
    assert len(test) == 2

    # First three entries in train must respect (timestamp, movieId) ascending
    assert train["movieId"].iloc[:3].tolist() == [10, 20, 30]
    assert val["movieId"].tolist() == [104]
    assert test["movieId"].tolist() == [105, 106]

    # Chronological monotonicity and zero overlap
    assert train["timestamp"].max() <= val["timestamp"].min()
    assert val["timestamp"].max() <= test["timestamp"].min()
    assert set(train["movieId"]).isdisjoint(val["movieId"])
    assert set(train["movieId"]).isdisjoint(test["movieId"])
    assert set(val["movieId"]).isdisjoint(test["movieId"])


def test_exact_split_boundaries_conserve_records_and_break_ties_deterministically():
    expected = {1: (63, 13, 14), 2: (119, 25, 26), 3: (126, 27, 27), 4: (2, 0, 1)}
    histories = {1: 90, 2: 170, 3: 180, 4: 3, 5: 2}
    ratings = pd.DataFrame(
        [
            (user, movie, 4.0, 100 + (movie - 1) // 10)
            for user, history in histories.items()
            for movie in range(1, history + 1)
        ],
        columns=["userId", "movieId", "rating", "timestamp"],
    )
    first = split_per_user_chronological(ratings.sample(frac=1, random_state=42))
    second = split_per_user_chronological(ratings.sample(frac=1, random_state=7))
    assert first[3] == second[3]
    assert first[3]["dropped_users_below_min_ratings"] == 1
    assert first[3]["dropped_rows_below_min_ratings"] == 2
    pairs = []
    for actual, repeat in zip(first[:3], second[:3]):
        pd.testing.assert_frame_equal(actual, repeat)
        pairs.append(set(zip(actual["userId"], actual["movieId"])))
    for user, (n_train, n_val, n_test) in expected.items():
        val_end = n_train + n_val
        assert [frame.loc[frame["userId"] == user, "movieId"].tolist() for frame in first[:3]] == [
            list(range(1, n_train + 1)),
            list(range(n_train + 1, val_end + 1)),
            list(range(val_end + 1, val_end + n_test + 1)),
        ]
    assert pairs[0].isdisjoint(pairs[1])
    assert pairs[0].isdisjoint(pairs[2])
    assert pairs[1].isdisjoint(pairs[2])
    assert sum(len(frame) for frame in first[:3]) + 2 == len(ratings)
    assert set.union(*pairs) == {
        (row.userId, row.movieId) for row in ratings.itertuples() if row.userId != 5
    }


def test_split_accepts_configurable_decimal_boundaries():
    ratings = pd.DataFrame({"userId": 1, "movieId": range(1, 51), "timestamp": 0})
    train, val, test, _ = split_per_user_chronological(
        ratings, train_fraction="0.58", validation_end_fraction=0.80
    )
    assert (len(train), len(val), len(test)) == (29, 11, 10)


@pytest.fixture
def local_data_config(tmp_path: Path):
    fixture_dir = Path(__file__).resolve().parent / "fixtures" / "input"
    raw_dir = tmp_path / "data" / "raw" / "ml-latest-small"
    raw_dir.mkdir(parents=True)
    shutil.copy2(fixture_dir / "movies.csv", raw_dir / "movies.csv")
    shutil.copy2(fixture_dir / "ratings.csv", raw_dir / "ratings.csv")

    cfg_path = tmp_path / "configs" / "config.yaml"
    cfg_path.parent.mkdir(parents=True)
    cfg = {
        "protocol_version": "1.0",
        "seed": 42,
        "paths": {
            "raw": "data/raw/ml-latest-small",
            "processed": "data/processed/v1",
            "results": "results",
            "figures": "figures",
        },
        "dataset": {
            "name": "ml-latest-small",
            "url": "https://example.com/ml-latest-small.zip",
            "sha256": None,
            "version": "v1",
            "min_ratings_per_user": 3,
        },
        "split": {
            "method": "per_user_chronological",
            "train_fraction": 0.70,
            "validation_end_fraction": 0.85,
            "sort_keys": ["timestamp", "movieId"],
        },
    }
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    return cfg_path, raw_dir


def pin_archive(config_path: Path, raw_dir: Path) -> Path:
    archive_path = raw_dir.with_suffix(".zip")
    with zipfile.ZipFile(archive_path, "w") as archive:
        for name in ("movies.csv", "ratings.csv"):
            archive.write(raw_dir / name, arcname=f"ml-latest-small/{name}")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["dataset"]["sha256"] = sha256_file(archive_path)
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return archive_path


def test_prepare_dataset_end_to_end_reproducible_on_fixture(tmp_path: Path, local_data_config):
    cfg_path, _ = local_data_config
    manifest_1 = prepare_dataset(cfg_path, download=False, root_dir=tmp_path)
    manifest_2 = prepare_dataset(cfg_path, root_dir=tmp_path)

    # Identical deterministic CSV hashes across runs
    for key in (
        "movies_csv_sha256",
        "train_csv_sha256",
        "validation_csv_sha256",
        "test_csv_sha256",
        "data_summary_json_sha256",
    ):
        assert manifest_1["hashes"][key] == manifest_2["hashes"][key]

    movies, train, val, test, loaded_manifest = load_processed_splits(
        tmp_path / "data" / "processed" / "v1"
    )
    assert len(movies) == 5
    # Fixture has 2 users x 4 ratings -> each user: 2 train, 1 val, 1 test
    assert len(train) == 4
    assert len(val) == 2
    assert len(test) == 2
    assert loaded_manifest["counts"]["split_users"] == 2

    with (tmp_path / "results" / "data_summary.json").open("r", encoding="utf-8") as f:
        summary = json.load(f)
    for required_key in ("dataset_version", "scope", "n_users", "n_movies", "n_ratings"):
        assert required_key in summary
    assert summary["train_eda"]["scope"] == "train_only"
    assert summary["qc_summary"]["no_genres_listed_movies"] == 1
    assert summary["train_eda"]["no_genres_listed_movies"] == 0


def test_pinned_source_rejects_missing_or_modified_archive_offline(tmp_path, local_data_config):
    cfg_path, raw_dir = local_data_config
    archive = pin_archive(cfg_path, raw_dir)
    archive.unlink()
    with pytest.raises(FileNotFoundError, match="Missing required ZIP archive"):
        prepare_dataset(cfg_path, download=False, root_dir=tmp_path)

    archive.write_bytes(b"not the pinned archive")
    for download in (False, True):
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            prepare_dataset(cfg_path, download=download, root_dir=tmp_path)
    assert not (tmp_path / "data/processed/v1/manifest.json").exists()


@pytest.mark.parametrize("name, mutation", [("movies.csv", "edit"), ("ratings.csv", "delete")])
def test_pinned_raw_csvs_must_match_archive(tmp_path, local_data_config, monkeypatch, name, mutation):
    cfg_path, raw_dir = local_data_config
    archive = pin_archive(cfg_path, raw_dir)
    target = raw_dir / name
    expected_bytes = target.read_bytes()
    if mutation == "edit":
        target.write_bytes(expected_bytes.replace(b"Synthetic A", b"Modified AA"))
    else:
        target.unlink()

    def unexpected_download(*args, **kwargs):
        pytest.fail("A good cached ZIP should be reused")

    monkeypatch.setattr("recsys.common.data._download_file", unexpected_download)
    with pytest.raises(ValueError, match=f"Missing or modified raw CSV .*{name}"):
        prepare_dataset(cfg_path, download=False, root_dir=tmp_path)
    online = prepare_dataset(cfg_path, root_dir=tmp_path)
    assert target.read_bytes() == expected_bytes
    offline = prepare_dataset(cfg_path, download=False, root_dir=tmp_path)
    assert online["hashes"] == offline["hashes"]
    assert offline["hashes"]["zip_sha256"] == sha256_file(archive)
    assert offline["hashes"][f"raw_{target.stem}_sha256"] == sha256_file(target)
    assert offline["downloaded_at_utc"] is not None


def test_bad_forced_download_preserves_verified_cache(tmp_path, local_data_config, monkeypatch):
    cfg_path, raw_dir = local_data_config
    archive = pin_archive(cfg_path, raw_dir)
    initial = prepare_dataset(cfg_path, download=False, root_dir=tmp_path)

    def bad_download(url, path):
        path.write_bytes(b"unexpected downloaded archive")

    monkeypatch.setattr("recsys.common.data._download_file", bad_download)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        prepare_dataset(cfg_path, force_download=True, root_dir=tmp_path)
    assert sha256_file(archive) == initial["hashes"]["zip_sha256"]
    assert verify_processed_artifacts(tmp_path / "data/processed/v1") == initial
    assert prepare_dataset(cfg_path, download=False, root_dir=tmp_path)["hashes"] == initial["hashes"]


@pytest.mark.parametrize("name", ["movies.csv", "train.csv", "validation.csv", "test.csv", "data_summary.json"])
def test_manifest_verification_rejects_modified_output(tmp_path, local_data_config, name):
    cfg_path, _ = local_data_config
    manifest = prepare_dataset(cfg_path, download=False, root_dir=tmp_path)
    processed = tmp_path / "data/processed/v1"
    summary_path = tmp_path / "results/data_summary.json"
    assert verify_processed_artifacts(processed, summary_path=summary_path) == manifest
    target = summary_path if name == summary_path.name else processed / name
    target.write_bytes(target.read_bytes() + b"\n")
    with pytest.raises(ValueError, match=f"SHA-256 mismatch .*{name}"):
        verify_processed_artifacts(processed, summary_path=summary_path)
    if target != summary_path:
        with pytest.raises(ValueError, match=f"SHA-256 mismatch .*{name}"):
            load_processed_splits(processed)


def test_processed_loader_requires_manifest_hash(tmp_path, local_data_config):
    cfg_path, _ = local_data_config
    manifest = prepare_dataset(cfg_path, download=False, root_dir=tmp_path)
    processed = tmp_path / "data/processed/v1"
    del manifest["hashes"]["test_csv_sha256"]
    (processed / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing or invalid manifest SHA-256 .*test_csv_sha256"):
        load_processed_splits(processed)
