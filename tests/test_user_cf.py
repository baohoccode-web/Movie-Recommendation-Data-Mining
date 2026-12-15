"""R2 — Unit tests for User-based CF: overlap, zero variance, neighbors, and contract."""

from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path

import pandas as pd
from pandas.testing import assert_frame_equal
import pytest

from recsys.user_cf import Recommender


def _make_config(
    similarity: str = "pearson",
    min_common_ratings: int = 3,
    neighbors: int = 10,
) -> dict:
    return {
        "models": {
            "user_cf": {
                "similarity": similarity,
                "min_common_ratings": min_common_ratings,
                "neighbors": neighbors,
            }
        }
    }


def test_fit_returns_self_and_validates_interface():
    ratings = pd.DataFrame(
        [
            (1, 10, 4.0),
            (1, 20, 5.0),
            (1, 30, 3.0),
            (2, 10, 4.5),
            (2, 20, 4.0),
            (2, 30, 2.0),
            (2, 40, 5.0),
        ],
        columns=["userId", "movieId", "rating"],
    )
    model = Recommender()
    assert model.fit(ratings, pd.DataFrame(), _make_config()) is model
    items = model.recommend(1, [40])
    assert isinstance(items, list)
    assert len(items) == 1
    assert type(items[0][0]) is int
    assert type(items[0][1]) is float


def test_recommend_before_fit_and_invalid_args_raise():
    with pytest.raises(RuntimeError, match="fit"):
        Recommender().recommend(1, [10])
    with pytest.raises(RuntimeError, match="fit"):
        Recommender().get_neighbors(1)

    ratings = pd.DataFrame([(1, 10, 4.0)], columns=["userId", "movieId", "rating"])
    model = Recommender().fit(ratings, pd.DataFrame(), _make_config())
    with pytest.raises(ValueError, match="top_k"):
        model.recommend(1, [10], top_k=-1)
    assert model.recommend(1, [10], top_k=0) == []

    with pytest.raises(ValueError, match="Unsupported similarity"):
        Recommender(similarity="jaccard").fit(ratings, pd.DataFrame(), _make_config())
    with pytest.raises(ValueError, match="min_common_ratings"):
        Recommender(min_common_ratings=0).fit(ratings, pd.DataFrame(), _make_config())
    with pytest.raises(ValueError, match="n_neighbors"):
        Recommender(n_neighbors=0).fit(ratings, pd.DataFrame(), _make_config())


def test_insufficient_overlap_excludes_neighbor_for_pearson_and_cosine():
    # User 1 and User 2 share only 2 movies (< min_common_ratings=3).
    ratings = pd.DataFrame(
        [
            (1, 1, 5.0),
            (1, 2, 4.0),
            (2, 1, 5.0),
            (2, 2, 4.0),
            (2, 3, 5.0),
        ],
        columns=["userId", "movieId", "rating"],
    )
    for sim in ("pearson", "cosine"):
        model = Recommender().fit(
            ratings, pd.DataFrame(), _make_config(similarity=sim, min_common_ratings=3)
        )
        assert model.get_neighbors(1) == []
        assert model.recommend(1, [3]) == []


def test_zero_variance_on_co_rated_items_is_excluded_in_pearson_but_valid_in_cosine():
    # User 1 gives constant rating 4.0 on co-rated {1, 2, 3} -> zero variance for Pearson.
    # User 2 gives [2.0, 4.0, 5.0] on {1, 2, 3} and 4.5 on movie 4.
    ratings = pd.DataFrame(
        [
            (1, 1, 4.0),
            (1, 2, 4.0),
            (1, 3, 4.0),
            (2, 1, 2.0),
            (2, 2, 4.0),
            (2, 3, 5.0),
            (2, 4, 4.5),
        ],
        columns=["userId", "movieId", "rating"],
    )
    pearson_model = Recommender().fit(
        ratings, pd.DataFrame(), _make_config(similarity="pearson")
    )
    assert pearson_model.get_neighbors(1) == []
    assert pearson_model.recommend(1, [4]) == []

    cosine_model = Recommender().fit(
        ratings, pd.DataFrame(), _make_config(similarity="cosine")
    )
    assert len(cosine_model.get_neighbors(1)) == 1
    assert cosine_model.recommend(1, [4]) == [(4, pytest.approx(4.5))]


def test_negative_and_zero_similarity_neighbors_are_filtered_out():
    # User 1 on {1, 2, 3}: [1, 3, 5]
    # User 2 on {1, 2, 3}: [5, 3, 1] -> Pearson = -1.0 (negative -> excluded)
    # User 3 on {1, 2, 3}: [1, 5, 1] -> centered [−4/3, +8/3, −4/3] dot [−2, 0, +2] = 0 -> excluded
    ratings = pd.DataFrame(
        [
            (1, 1, 1.0),
            (1, 2, 3.0),
            (1, 3, 5.0),
            (2, 1, 5.0),
            (2, 2, 3.0),
            (2, 3, 1.0),
            (2, 4, 5.0),
            (3, 1, 1.0),
            (3, 2, 5.0),
            (3, 3, 1.0),
            (3, 5, 5.0),
        ],
        columns=["userId", "movieId", "rating"],
    )
    model = Recommender().fit(
        ratings, pd.DataFrame(), _make_config(similarity="pearson")
    )
    assert model.get_neighbors(1) == []
    assert model.recommend(1, [4, 5]) == []


def test_cosine_computes_strictly_on_co_rated_items_not_zero_imputed():
    # If missing ratings were zero-imputed, User 2's extra rating on movie 10 (5.0)
    # and User 1's extra rating on movie 20 (5.0) would lower cosine below 1.0.
    # Strictly on co-rated {1, 2, 3}, User 1 = [2, 3, 4] and User 2 = [4, 6, 8] (scaled 2x) -> cosine == 1.0.
    ratings = pd.DataFrame(
        [
            (1, 1, 2.0),
            (1, 2, 3.0),
            (1, 3, 4.0),
            (1, 20, 5.0),
            (2, 1, 4.0),
            (2, 2, 6.0),
            (2, 3, 8.0),
            (2, 10, 5.0),
        ],
        columns=["userId", "movieId", "rating"],
    )
    model = Recommender().fit(
        ratings, pd.DataFrame(), _make_config(similarity="cosine", min_common_ratings=3)
    )
    nbrs = model.get_neighbors(1)
    assert len(nbrs) == 1
    assert nbrs[0][0] == 2
    assert nbrs[0][1] == pytest.approx(1.0)


def test_hand_calculated_pearson_and_weighted_average_prediction():
    # User 1 co-rated {1, 2, 3}: [2.0, 3.0, 4.0] -> centered [-1, 0, +1], norm = sqrt(2)
    # User 2 co-rated {1, 2, 3}: [1.0, 2.0, 3.0] -> centered [-1, 0, +1], Pearson = 1.0
    #   User 2 rates candidate 10 = 5.0, candidate 11 = 2.0
    # User 3 co-rated {1, 2, 3}: [2.0, 4.0, 3.0] -> centered [-1, +1, 0], norm = sqrt(2)
    #   dot = (-1)*(-1) + 0*(+1) + 1*0 = 1 -> Pearson = 1 / (sqrt(2)*sqrt(2)) = 0.5
    #   User 3 rates candidate 10 = 2.0, candidate 12 = 4.5 (does NOT rate 11)
    # Expected predictions for User 1:
    #   movie 10: (1.0*5.0 + 0.5*2.0) / (1.0 + 0.5) = 6.0 / 1.5 = 4.0
    #   movie 11: only User 2 rated -> 2.0
    #   movie 12: only User 3 rated -> 4.5
    #   movie 13: unrated by all neighbors -> NOT returned (no fallback)
    ratings = pd.DataFrame(
        [
            (1, 1, 2.0),
            (1, 2, 3.0),
            (1, 3, 4.0),
            (2, 1, 1.0),
            (2, 2, 2.0),
            (2, 3, 3.0),
            (2, 10, 5.0),
            (2, 11, 2.0),
            (3, 1, 2.0),
            (3, 2, 4.0),
            (3, 3, 3.0),
            (3, 10, 2.0),
            (3, 12, 4.5),
        ],
        columns=["userId", "movieId", "rating"],
    )
    model = Recommender().fit(
        ratings, pd.DataFrame(), _make_config(similarity="pearson", neighbors=10)
    )
    assert model.get_neighbors(1) == [
        (2, pytest.approx(1.0)),
        (3, pytest.approx(0.5)),
    ]
    recs = model.recommend(1, [13, 11, 10, 12], top_k=10)
    assert recs == [
        (12, pytest.approx(4.5)),
        (10, pytest.approx(4.0)),
        (11, pytest.approx(2.0)),
    ]


def test_hand_calculated_cosine_and_weighted_average_prediction():
    # User 1 co-rated {1, 2, 3}: [3, 4, 0? no, 5] -> use [3.0, 4.0, 5.0], norm = sqrt(50)
    # User 2 co-rated {1, 2, 3}: [3.0, 4.0, 5.0] -> cosine = 1.0, rates movie 10 = 4.0
    # User 3 co-rated {1, 2, 3}: [4.0, 3.0, 5.0] -> dot = 12+12+25 = 49, norm = sqrt(50), cosine = 49/50 = 0.98
    #   User 3 rates movie 10 = 2.0
    # Weighted avg for movie 10 = (1.0*4.0 + 0.98*2.0) / (1.0 + 0.98) = 5.96 / 1.98
    ratings = pd.DataFrame(
        [
            (1, 1, 3.0),
            (1, 2, 4.0),
            (1, 3, 5.0),
            (2, 1, 3.0),
            (2, 2, 4.0),
            (2, 3, 5.0),
            (2, 10, 4.0),
            (3, 1, 4.0),
            (3, 2, 3.0),
            (3, 3, 5.0),
            (3, 10, 2.0),
        ],
        columns=["userId", "movieId", "rating"],
    )
    model = Recommender().fit(
        ratings, pd.DataFrame(), _make_config(similarity="cosine", neighbors=10)
    )
    expected_score = (1.0 * 4.0 + 0.98 * 2.0) / (1.0 + 0.98)
    assert model.recommend(1, [10]) == [(10, pytest.approx(expected_score))]


def test_global_top_n_neighbors_truncates_before_candidate_scoring():
    # User 1 has 3 positive neighbors on {1, 2, 3}:
    #   User 2 (sim=1.0) does NOT rate candidate 99
    #   User 3 (sim=1.0) does NOT rate candidate 99
    #   User 4 (sim=0.5) DOES rate candidate 99 = 5.0
    # With neighbors=2 (global top-N per user), only Users 2 and 3 are selected,
    # so candidate 99 has no ratings from top-N neighbors -> returns [] (no fallback).
    # With neighbors=3, User 4 is included -> returns [(99, 5.0)].
    ratings = pd.DataFrame(
        [
            (1, 1, 1.0),
            (1, 2, 2.0),
            (1, 3, 3.0),
            (2, 1, 2.0),
            (2, 2, 3.0),
            (2, 3, 4.0),
            (3, 1, 3.0),
            (3, 2, 4.0),
            (3, 3, 5.0),
            (4, 1, 2.0),
            (4, 2, 4.0),
            (4, 3, 3.0),
            (4, 99, 5.0),
        ],
        columns=["userId", "movieId", "rating"],
    )
    model_n2 = Recommender().fit(
        ratings, pd.DataFrame(), _make_config(similarity="pearson", neighbors=2)
    )
    assert model_n2.get_neighbors(1) == [(2, pytest.approx(1.0)), (3, pytest.approx(1.0))]
    assert model_n2.recommend(1, [99]) == []

    model_n3 = Recommender().fit(
        ratings, pd.DataFrame(), _make_config(similarity="pearson", neighbors=3)
    )
    assert model_n3.recommend(1, [99]) == [(99, pytest.approx(5.0))]


def test_neighbor_tie_breaking_uses_ascending_user_id():
    # Users 10 and 2 both have identical Pearson similarity (1.0) to User 1.
    # With neighbors=1, User 2 must win over User 10 deterministically.
    ratings = pd.DataFrame(
        [
            (1, 1, 1.0),
            (1, 2, 2.0),
            (1, 3, 3.0),
            (10, 1, 1.0),
            (10, 2, 2.0),
            (10, 3, 3.0),
            (10, 50, 5.0),
            (2, 1, 2.0),
            (2, 2, 3.0),
            (2, 3, 4.0),
            (2, 60, 4.0),
        ],
        columns=["userId", "movieId", "rating"],
    )
    model = Recommender().fit(
        ratings, pd.DataFrame(), _make_config(similarity="pearson", neighbors=1)
    )
    assert model.get_neighbors(1) == [(2, pytest.approx(1.0))]
    assert model.recommend(1, [50, 60]) == [(60, pytest.approx(4.0))]


def test_candidate_dedup_filtering_and_movie_id_tie_breaking():
    ratings = pd.DataFrame(
        [
            (1, 1, 1.0),
            (1, 2, 2.0),
            (1, 3, 3.0),
            (2, 1, 1.0),
            (2, 2, 2.0),
            (2, 3, 3.0),
            (2, 30, 4.0),
            (2, 10, 4.0),
            (2, 20, 5.0),
        ],
        columns=["userId", "movieId", "rating"],
    )
    model = Recommender().fit(ratings, pd.DataFrame(), _make_config())
    # Candidate 20 is omitted from candidates -> must not appear.
    # Candidates 30 and 10 tie at 4.0 -> 10 before 30. Duplicate 30 is deduplicated.
    assert model.recommend(1, [30, 30, 10, 999], top_k=2) == [
        (10, pytest.approx(4.0)),
        (30, pytest.approx(4.0)),
    ]


def test_unknown_user_empty_fit_and_refit_state_reset():
    empty_df = pd.DataFrame(columns=["userId", "movieId", "rating"])
    model = Recommender().fit(empty_df, pd.DataFrame(), _make_config())
    assert model.recommend(1, [10, 20]) == []

    ratings = pd.DataFrame(
        [
            (1, 1, 1.0),
            (1, 2, 2.0),
            (1, 3, 3.0),
            (2, 1, 2.0),
            (2, 2, 3.0),
            (2, 3, 4.0),
            (2, 4, 5.0),
        ],
        columns=["userId", "movieId", "rating"],
    )
    model.fit(ratings, pd.DataFrame(), _make_config())
    assert model.recommend(999, [4]) == []
    assert model.recommend(1, [4]) == [(4, pytest.approx(5.0))]

    # Refit on empty replaces previous state.
    model.fit(empty_df, pd.DataFrame(), _make_config())
    assert model.recommend(1, [4]) == []


def test_inputs_not_mutated_and_fit_order_independent():
    ratings = pd.DataFrame(
        [
            (1, 1, 1.0),
            (1, 2, 2.0),
            (1, 3, 3.0),
            (2, 1, 2.0),
            (2, 2, 3.0),
            (2, 3, 4.0),
            (2, 4, 5.0),
            (3, 1, 1.0),
            (3, 2, 3.0),
            (3, 3, 2.0),
            (3, 4, 3.0),
        ],
        columns=["userId", "movieId", "rating"],
    )
    movies = pd.DataFrame({"movieId": [1, 2, 3, 4], "title": ["A", "B", "C", "D"]})
    config = _make_config(similarity="pearson", neighbors=10)

    orig_ratings = ratings.copy(deep=True)
    orig_movies = movies.copy(deep=True)
    orig_config = deepcopy(config)
    candidates = [4, 99]
    orig_candidates = candidates.copy()

    m1 = Recommender().fit(ratings, movies, config)
    m2 = Recommender().fit(ratings.sample(frac=1, random_state=42), movies, config)

    assert m1.recommend(1, candidates) == m2.recommend(1, candidates)
    assert_frame_equal(ratings, orig_ratings)
    assert_frame_equal(movies, orig_movies)
    assert config == orig_config
    assert candidates == orig_candidates


def test_existing_synthetic_fixture():
    # In tests/fixtures/input/ratings.csv:
    #   User 1 rated {1: 4.0, 2: 5.0, 3: 2.0, 4: 4.0}
    #   User 2 rated {1: 4.5, 2: 3.0, 3: 4.0, 5: 5.0}
    # Co-rated {1, 2, 3}: Pearson < 0 (filtered out), Cosine > 0.
    fixture_dir = Path(__file__).parent / "fixtures" / "input"
    ratings = pd.read_csv(fixture_dir / "ratings.csv")
    movies = pd.read_csv(fixture_dir / "movies.csv")

    pearson_model = Recommender().fit(
        ratings, movies, _make_config(similarity="pearson", min_common_ratings=3)
    )
    assert pearson_model.recommend(1, [5]) == []

    cosine_model = Recommender().fit(
        ratings, movies, _make_config(similarity="cosine", min_common_ratings=3)
    )
    assert cosine_model.recommend(1, [5]) == [(5, pytest.approx(5.0))]
    assert cosine_model.recommend(2, [4]) == [(4, pytest.approx(4.0))]


def test_duplicate_pairs_raise_and_fit_does_not_retain_mutable_references():
    dup_ratings = pd.DataFrame(
        [(1, 10, 4.0), (1, 10, 5.0)],
        columns=["userId", "movieId", "rating"],
    )
    with pytest.raises(ValueError, match="duplicate"):
        Recommender().fit(dup_ratings, pd.DataFrame(), _make_config())

    ratings = pd.DataFrame(
        [
            (1, 1, 1.0),
            (1, 2, 2.0),
            (1, 3, 3.0),
            (2, 1, 2.0),
            (2, 2, 3.0),
            (2, 3, 4.0),
            (2, 4, 5.0),
        ],
        columns=["userId", "movieId", "rating"],
    )
    list_config = {
        "models": {
            "user_cf": {
                "similarity": ["pearson", "cosine"],
                "min_common_ratings": 3,
                "neighbors": [10, 20, 40],
            }
        }
    }
    model = Recommender().fit(ratings, pd.DataFrame(), list_config)
    ratings.loc[:, "rating"] = 1.0
    list_config["models"]["user_cf"]["similarity"] = ["cosine"]
    assert model.similarity == "pearson"
    assert model.n_neighbors == 10
    assert model.recommend(1, [4]) == [(4, pytest.approx(5.0))]
