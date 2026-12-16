"""R3: Clustering-based recommender (K-means / Agglomerative Ward). Protocol v1.0 §4.

User vector = genre proportions of the user's liked movies (rating >= threshold) in fit:
each liked movie with valid genres spreads a total weight of 1 evenly over its genres,
then the vector is normalised by its total weight (sums to 1). Users without any liked
movie with a valid genre get a zero vector, are not clustered and fully fall back.

Score of a candidate movie = number of users in the same cluster who liked it in fit.
Only candidates with a positive score are returned (runner adds fallback).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans

NO_GENRES_LABEL = "(no genres listed)"
ALGORITHMS = ("kmeans", "agglomerative_ward")


def genre_vocabulary(movies: pd.DataFrame) -> list[str]:
    genres = set()
    for value in movies["genres"].astype(str):
        genres.update(g for g in value.split("|") if g and g != NO_GENRES_LABEL)
    return sorted(genres)


def build_user_vectors(
    fit_ratings: pd.DataFrame, movies: pd.DataFrame, threshold: float
) -> tuple[pd.DataFrame, list[str]]:
    """Return (user × genre proportion matrix, genre list). Zero rows = no valid genre."""
    vocab = genre_vocabulary(movies)
    index = {g: i for i, g in enumerate(vocab)}
    movie_genres = {
        int(m): [g for g in str(gs).split("|") if g in index]
        for m, gs in zip(movies["movieId"], movies["genres"])
    }
    users = sorted(int(u) for u in fit_ratings["userId"].unique())
    row_of = {u: i for i, u in enumerate(users)}
    matrix = np.zeros((len(users), len(vocab)), dtype=float)
    liked = fit_ratings.loc[fit_ratings["rating"] >= threshold, ["userId", "movieId"]]
    for u, m in zip(liked["userId"], liked["movieId"]):
        genres = movie_genres.get(int(m), [])
        if not genres:
            continue
        w = 1.0 / len(genres)
        for g in genres:
            matrix[row_of[int(u)], index[g]] += w
    totals = matrix.sum(axis=1, keepdims=True)
    np.divide(matrix, totals, out=matrix, where=totals > 0)
    return pd.DataFrame(matrix, index=pd.Index(users, name="userId"), columns=vocab), vocab


def cluster_vectors(X: np.ndarray, algorithm: str, k: int, seed: int, n_init: int = 10):
    """Fit one clustering on non-zero vectors; return (labels, fitted estimator)."""
    if algorithm == "kmeans":
        est = KMeans(n_clusters=k, n_init=n_init, random_state=seed)
    elif algorithm == "agglomerative_ward":
        est = AgglomerativeClustering(n_clusters=k, linkage="ward", metric="euclidean")
    else:
        raise ValueError(f"Unknown algorithm {algorithm!r}; expected one of {ALGORITHMS}")
    labels = est.fit_predict(X)
    return labels, est


class Recommender:
    """Recommend movies popular among the liked lists of a user's cluster."""

    def __init__(self, algorithm: str = "kmeans", k: int = 4):
        if algorithm not in ALGORITHMS:
            raise ValueError(f"algorithm must be one of {ALGORITHMS}")
        if k < 1:
            raise ValueError("k must be >= 1")
        self.algorithm = algorithm
        self.k = int(k)
        self.vectors: pd.DataFrame | None = None
        self.user_cluster: dict[int, int] = {}
        self.cluster_scores: dict[int, Counter] = {}
        self.estimator = None

    def fit(
        self, fit_ratings: pd.DataFrame, movies: pd.DataFrame, config: Mapping[str, Any]
    ) -> "Recommender":
        """Only learn from fit; never reads holdout. Returns self."""
        threshold = float(config["evaluation"]["relevance_threshold"])
        seed = int(config.get("seed", 42))
        n_init = int(config.get("models", {}).get("clustering", {}).get("kmeans_n_init", 10))

        vectors, _ = build_user_vectors(fit_ratings, movies, threshold)
        self.vectors = vectors
        nonzero = vectors.loc[vectors.sum(axis=1) > 0]
        self.user_cluster, self.cluster_scores = {}, {}
        if len(nonzero) == 0:
            return self
        k = min(self.k, len(nonzero))  # cannot have more clusters than users
        labels, self.estimator = cluster_vectors(
            nonzero.to_numpy(), self.algorithm, k, seed, n_init
        )
        self.user_cluster = {int(u): int(c) for u, c in zip(nonzero.index, labels)}

        liked = fit_ratings.loc[fit_ratings["rating"] >= threshold, ["userId", "movieId"]]
        liked = liked.assign(cluster=liked["userId"].map(self.user_cluster)).dropna()
        for c, group in liked.groupby("cluster"):
            # count distinct users per movie inside the cluster
            counts = group.drop_duplicates(["userId", "movieId"])["movieId"].value_counts()
            self.cluster_scores[int(c)] = Counter({int(m): int(n) for m, n in counts.items()})
        return self

    def recommend(
        self, user_id: int, candidates: Iterable[int], top_k: int = 10
    ) -> list[tuple[int, float]]:
        """list[(movie_id, score)] without fallback, only from candidates, score > 0."""
        if self.vectors is None:
            raise RuntimeError("Call fit before recommend")
        cluster = self.user_cluster.get(int(user_id))
        if cluster is None or top_k <= 0:
            return []  # zero vector / unknown user -> runner falls back entirely
        scores = self.cluster_scores.get(cluster, Counter())
        cand = set(int(m) for m in candidates)
        scored = [(m, s) for m, s in scores.items() if s > 0 and m in cand]
        scored.sort(key=lambda x: (-x[1], x[0]))
        return [(m, float(s)) for m, s in scored[:top_k]]

    # ---------- reporting helpers (F2 / RQ3) ----------
    def cluster_sizes(self) -> pd.DataFrame:
        s = pd.Series(self.user_cluster).value_counts().sort_index()
        n_zero = 0 if self.vectors is None else int((self.vectors.sum(axis=1) == 0).sum())
        df = s.rename_axis("cluster").reset_index(name="n_users")
        return pd.concat(
            [df, pd.DataFrame([{"cluster": "zero_vector_fallback", "n_users": n_zero}])],
            ignore_index=True,
        )

    def cluster_profiles(self, top_n: int = 5) -> pd.DataFrame:
        """Mean genre proportion per cluster + its top genres (for the RQ3 table)."""
        assert self.vectors is not None
        members = self.vectors.loc[list(self.user_cluster)]
        labels = pd.Series(self.user_cluster).loc[members.index]
        profile = members.groupby(labels.values).mean()
        profile.index.name = "cluster"
        profile["top_genres"] = profile.apply(
            lambda r: ", ".join(f"{g} ({r[g]:.2f})" for g in r.nlargest(top_n).index), axis=1
        )
        return profile
