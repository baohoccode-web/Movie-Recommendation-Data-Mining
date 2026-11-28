"""R1: Popularity baseline tests using synthetic data only."""

from copy import deepcopy
from pathlib import Path

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from recsys.common.baseline import Recommender


@pytest.fixture
def config():
    return {"evaluation": {"relevance_threshold": 4.0}}


@pytest.fixture
def ratings():
    return pd.DataFrame(
        [
            (1, 20, 5.0),
            (2, 20, 4.0),
            (3, 20, 4.5),
            (1, 10, 4.0),
            (2, 10, 4.5),
            (1, 30, 5.0),
            (2, 30, 4.0),
            (1, 40, 3.5),
            (2, 40, 2.0),
            (3, 40, 1.0),
            (1, 50, 4.0),
        ],
        columns=["userId", "movieId", "rating"],
    )


@pytest.fixture
def movies():
    return pd.DataFrame(
        {
            "movieId": [60, 40, 20, 10, 50, 30],
            "title": ["Unrated", "Low", "Popular", "Tie A", "One", "Tie B"],
            "genres": ["(no genres listed)"] * 6,
        }
    )


@pytest.fixture
def model(ratings, movies, config):
    return Recommender().fit(ratings, movies, config)


def test_fit_returns_self(ratings, movies, config):
    model = Recommender()
    assert model.fit(ratings, movies, config) is model


def test_counts_relevant_ratings_and_ranks_descending(model):
    assert model.recommend(1, [60, 50, 40, 30, 20, 10]) == [
        (20, 3.0),
        (10, 2.0),
        (30, 2.0),
        (50, 1.0),
        (40, 0.0),
        (60, 0.0),
    ]


@pytest.mark.parametrize("rating", [3.5, 4.0])
def test_ties_use_numeric_movie_id_order(rating, config):
    ratings = pd.DataFrame({"movieId": [100, 10, 2], "rating": [rating] * 3})
    model = Recommender().fit(ratings, pd.DataFrame(), config)
    score = 1.0 if rating >= 4.0 else 0.0
    assert model.recommend(1, [100, 10, 2], top_k=2) == [(2, score), (10, score)]


@pytest.mark.parametrize(
    ("threshold", "expected"),
    [
        (3.5, [(1, 1.0), (2, 1.0), (3, 1.0), (4, 1.0)]),
        (4.0, [(2, 1.0), (3, 1.0), (4, 1.0), (1, 0.0)]),
        (4.5, [(3, 1.0), (4, 1.0), (1, 0.0), (2, 0.0)]),
    ],
)
def test_configured_threshold_is_inclusive(threshold, expected):
    ratings = pd.DataFrame(
        {"movieId": [1, 2, 3, 4], "rating": [3.5, 4.0, 4.5, 5.0]}
    )
    config = {"evaluation": {"relevance_threshold": threshold}}
    model = Recommender().fit(ratings, pd.DataFrame(), config)
    assert model.recommend(1, [4, 3, 2, 1]) == expected


def test_only_supplied_candidates_are_returned(model):
    assert model.recommend(1, {50, 10, 60}) == [(10, 2.0), (50, 1.0), (60, 0.0)]


def test_candidates_are_deduplicated_before_top_k(model):
    candidates = [20, 20, 20, 30, 10, 30, 50]
    assert model.recommend(1, candidates, top_k=3) == [
        (20, 3.0), (10, 2.0), (30, 2.0)
    ]


@pytest.mark.parametrize("top_k", [0, 1, 3, 6, 20])
def test_top_k_truncation_and_fewer_candidates(model, top_k):
    expected = [(20, 3.0), (10, 2.0), (30, 2.0), (50, 1.0), (40, 0.0), (60, 0.0)]
    assert model.recommend(1, [60, 50, 40, 30, 20, 10], top_k) == expected[:top_k]


def test_default_top_k_is_ten(model):
    assert model.recommend(1, range(100, 112)) == [
        (movie_id, 0.0) for movie_id in range(100, 110)
    ]


def test_empty_candidates(model):
    assert model.recommend(1, []) == []


def test_candidates_with_no_relevant_fit_ratings_receive_zero(model):
    # 40 has only low ratings, 60 is metadata-only, and 70 is absent from fit.
    assert model.recommend(1, [70, 60, 40]) == [(40, 0.0), (60, 0.0), (70, 0.0)]


def test_empty_fit_ratings(movies, config):
    ratings = pd.DataFrame(columns=["userId", "movieId", "rating"])
    model = Recommender().fit(ratings, movies, config)
    assert model.recommend(1, [30, 10, 20]) == [(10, 0.0), (20, 0.0), (30, 0.0)]


def test_results_are_consistent_across_calls_users_and_candidate_order(model):
    expected = [(20, 3.0), (10, 2.0), (30, 2.0)]
    assert model.recommend(1, [30, 20, 10]) == expected
    assert model.recommend(1, [30, 20, 10]) == expected
    assert model.recommend(999, {10, 20, 30}) == expected
    assert model.recommend(1, iter([10, 30, 20])) == expected


def test_fit_rating_order_does_not_affect_results(ratings, movies, config):
    original = Recommender().fit(ratings, movies, config)
    shuffled = Recommender().fit(ratings.sample(frac=1, random_state=42), movies, config)
    candidates = [30, 20, 50, 10, 60, 40]
    assert original.recommend(1, candidates) == shuffled.recommend(1, candidates)


def test_inputs_are_not_mutated(ratings, movies, config):
    original_ratings = ratings.copy(deep=True)
    original_movies = movies.copy(deep=True)
    original_config = deepcopy(config)
    candidates = [60, 20, 10, 20, 40]
    original_candidates = candidates.copy()

    model = Recommender().fit(ratings, movies, config)
    model.recommend(1, candidates)

    assert_frame_equal(ratings, original_ratings)
    assert_frame_equal(movies, original_movies)
    assert config == original_config
    assert candidates == original_candidates


def test_fit_does_not_retain_input_dataframe_references(ratings, movies, config):
    model = Recommender().fit(ratings, movies, config)
    ratings.loc[:, "rating"] = 0.5
    movies.loc[:, "movieId"] = 999
    config["evaluation"]["relevance_threshold"] = 5.0
    assert model.recommend(1, [20, 10]) == [(20, 3.0), (10, 2.0)]


def test_refit_replaces_previous_counts(model, movies, config):
    new_fit = pd.DataFrame({"movieId": [60], "rating": [4.0]})
    assert model.fit(new_fit, movies, config) is model
    assert model.recommend(1, [20, 60]) == [(60, 1.0), (20, 0.0)]

    model.fit(new_fit.iloc[:0], movies, config)
    assert model.recommend(1, [60, 20]) == [(20, 0.0), (60, 0.0)]


def test_fit_uses_only_the_supplied_subset(movies, config):
    ratings = pd.DataFrame({"movieId": [10, 20, 20], "rating": [4.0, 5.0, 5.0]})
    model = Recommender().fit(ratings.iloc[:1], movies, config)
    assert model.recommend(1, [20, 10]) == [(10, 1.0), (20, 0.0)]


def test_existing_synthetic_fixture(config):
    fixture_dir = Path(__file__).parent / "fixtures" / "input"
    ratings = pd.read_csv(fixture_dir / "ratings.csv")
    movies = pd.read_csv(fixture_dir / "movies.csv")
    model = Recommender().fit(ratings, movies, config)
    assert model.recommend(1, movies["movieId"]) == [
        (1, 2.0), (2, 1.0), (3, 1.0), (4, 1.0), (5, 1.0)
    ]


def test_output_uses_native_python_id_and_score_types(model, movies):
    items = model.recommend(1, movies["movieId"])
    assert isinstance(items, list)
    assert all(
        isinstance(item, tuple)
        and len(item) == 2
        and type(item[0]) is int
        and type(item[1]) is float
        for item in items
    )


def test_recommend_before_fit_raises():
    with pytest.raises(RuntimeError, match="fit"):
        Recommender().recommend(1, [10])


def test_negative_top_k_raises(model):
    with pytest.raises(ValueError, match="top_k"):
        model.recommend(1, [10, 20], top_k=-1)
