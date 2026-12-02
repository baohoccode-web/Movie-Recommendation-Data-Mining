"""R1: Deterministic popularity baseline for protocol v1.0, sections 3–6."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import pandas as pd


class Recommender:
    """Rank candidates by relevant fit-rating count, then ascending movieId."""

    def __init__(self) -> None:
        self._popularity: dict[int, int] | None = None

    def fit(
        self,
        fit_ratings: pd.DataFrame,
        movies: pd.DataFrame,
        config: Mapping[str, Any],
    ) -> Recommender:
        """Learn relevant-rating counts from the supplied fit data; return self.

        ``fit_ratings`` must contain cleaned ``movieId`` and ``rating`` columns
        with one row per user/movie pair, as specified by the data protocol.
        Ratings at or above ``config['evaluation']['relevance_threshold']``
        contribute one count each. No files or holdout data are read.

        ``movies`` is accepted for the shared interface; movie metadata is not
        needed for popularity. Inputs are not mutated, and refitting replaces
        the previous counts.
        """
        threshold = config["evaluation"]["relevance_threshold"]
        relevant_movie_ids = fit_ratings.loc[
            fit_ratings["rating"] >= threshold, "movieId"
        ]
        self._popularity = {
            int(movie_id): int(count)
            for movie_id, count in relevant_movie_ids.value_counts(sort=False).items()
        }
        return self

    def recommend(
        self, user_id: int, candidates: Iterable[int], top_k: int = 10
    ) -> list[tuple[int, float]]:
        """Return up to ``top_k`` unique ``(movie_id, count)`` pairs.

        Candidates are integer movie IDs, ranked by decreasing relevant-rating
        count and then increasing movieId. Candidates with no relevant fit
        ratings receive score 0 and remain eligible. Scores are returned as
        floats for the shared interface.

        ``user_id`` is accepted for interface compatibility; popularity is not
        personalized. The caller owns candidate construction and seen-item
        exclusion. This method neither adds candidates nor performs fallback.

        Raise RuntimeError before fit and ValueError for a negative ``top_k``.
        A zero ``top_k`` returns an empty list. Candidates are not mutated.
        """
        popularity = self._popularity
        if popularity is None:
            raise RuntimeError("Call fit before recommend")
        if top_k < 0:
            raise ValueError("top_k must be non-negative")
        if top_k == 0:
            return []

        # Deduplicate before truncation so repeated IDs cannot consume slots.
        ranked_candidates = sorted(
            set(candidates),
            key=lambda movie_id: (-popularity.get(movie_id, 0), movie_id),
        )
        return [
            (int(movie_id), float(popularity.get(movie_id, 0)))
            for movie_id in ranked_candidates[:top_k]
        ]
