"""R3 — Clustering tests: genre vectors, empty vector, candidates, both algorithms."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from recsys.clustering import Recommender, build_user_vectors

FIXTURE = Path(__file__).parent / "fixtures" / "input"
CONFIG = {"seed": 42, "evaluation": {"relevance_threshold": 4.0},
          "models": {"clustering": {"kmeans_n_init": 10}}}


@pytest.fixture
def movies():
    return pd.read_csv(FIXTURE / "movies.csv")


@pytest.fixture
def fit_ratings():
    return pd.read_csv(FIXTURE / "ratings.csv")


def test_vector_hand_calculated(fit_ratings, movies):
    vec, vocab = build_user_vectors(fit_ratings, movies, 4.0)
    assert vocab == ["Action", "Comedy", "Drama"]  # "(no genres listed)" excluded
    # user 1 likes 1 (Action|Comedy → .5/.5), 2 (Comedy → 1), 4 (no genre → ignored)
    np.testing.assert_allclose(vec.loc[1].to_numpy(), [0.25, 0.75, 0.0])
    # user 2 likes 1 (.5/.5), 3 (Action 1), 5 (Drama 1) → total 3
    np.testing.assert_allclose(vec.loc[2].to_numpy(), [0.5, 1 / 6, 1 / 3])
    np.testing.assert_allclose(vec.sum(axis=1).to_numpy(), [1.0, 1.0])


def test_user_without_valid_genre_gets_zero_vector_and_no_items(movies):
    fit = pd.DataFrame({"userId": [1, 2, 2], "movieId": [4, 1, 2],
                        "rating": [5.0, 5.0, 4.0], "timestamp": [1, 2, 3]})
    model = Recommender("kmeans", k=2).fit(fit, movies, CONFIG)
    assert model.vectors.loc[1].sum() == 0
    assert 1 not in model.user_cluster
    assert model.recommend(1, [1, 2, 3, 5]) == []  # runner will fully fall back


@pytest.mark.parametrize("algo", ["kmeans", "agglomerative_ward"])
def test_recommend_only_candidates_sorted(algo, movies):
    fit = pd.DataFrame({
        "userId":  [1, 1, 2, 2, 2, 3, 3],
        "movieId": [2, 1, 2, 1, 5, 3, 5],
        "rating":  [5, 4, 5, 5, 4, 5, 5.0],
        "timestamp": range(7),
    })
    model = Recommender(algo, k=2).fit(fit, movies, CONFIG)
    # users 1 and 2 (comedy-heavy) end up together, user 3 alone
    assert model.user_cluster[1] == model.user_cluster[2] != model.user_cluster[3]
    items = model.recommend(1, candidates=[3, 4, 5], top_k=10)
    assert items == [(5, 1.0)]  # only user 2 in the cluster liked 5; 3/4 score 0
    assert all(m in {3, 4, 5} for m, _ in items)


def test_k_larger_than_users_is_capped(fit_ratings, movies):
    model = Recommender("agglomerative_ward", k=8).fit(fit_ratings, movies, CONFIG)
    assert len(set(model.user_cluster.values())) <= 2


def test_recommend_before_fit_raises():
    with pytest.raises(RuntimeError):
        Recommender().recommend(1, [1, 2])
