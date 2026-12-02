"""R2 — Tests for data QC, chronological splitting, manifest and summary."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import pandas as pd
import pytest
import yaml

from recsys.common.data import (
    NO_GENRES_LABEL,
    clean_movies,
    clean_ratings,
    load_processed_splits,
    prepare_dataset,
    split_per_user_chronological,
)


def test_clean_movies_normalizes_missing_genres_and_rejects_inconsistent_duplicates():
    movies = pd.DataFrame(
        [
            {"movieId": 1, "title": "Movie A", "genres": "Action|Comedy"},
            {"movieId": 1, "title": "Movie A", "genres": "Action|Comedy"},  # exact dup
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
    assert log["exact_duplicate_movies_dropped"] == 1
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


def test_prepare_dataset_end_to_end_reproducible_on_fixture(tmp_path: Path):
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

    manifest_1 = prepare_dataset(cfg_path, download=False, root_dir=tmp_path)
    manifest_2 = prepare_dataset(cfg_path, download=False, root_dir=tmp_path)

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
    assert summary["train_eda"]["no_genres_listed_movies"] == 1
