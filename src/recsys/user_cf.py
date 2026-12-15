"""R2: User-based Collaborative Filtering (Pearson/Cosine on co-rated items).

Implements the ``user_cf`` model contract from ``docs/03_analysis_protocol.md``
(v1.0, sections 4 and 6):
- Sparse rating matrix without imputing missing entries with zero.
- Pairwise Pearson or Cosine similarity computed strictly on co-rated items.
- Minimum co-rated overlap threshold (``min_common_ratings``, default 3).
- Strictly positive neighbor similarities only, global top-N neighbors per user.
- Similarity-weighted average rating prediction for candidate items; returns
  only model-scored items (no fallback inside this module).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

SUPPORTED_SIMILARITIES = ("pearson", "cosine")
_EPS = 1e-12


def _extract_user_cf_config(config: Mapping[str, Any] | None) -> Mapping[str, Any]:
    if config is None:
        return {}
    if not isinstance(config, Mapping):
        raise TypeError("config must be a mapping")
    models_cfg = config.get("models")
    if isinstance(models_cfg, Mapping) and isinstance(models_cfg.get("user_cf"), Mapping):
        return models_cfg["user_cf"]
    if isinstance(config.get("user_cf"), Mapping):
        return config["user_cf"]
    return {}


def _resolve_scalar(value: Any, default: Any) -> Any:
    if value is None:
        return default
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if len(value) == 0:
            raise ValueError("Hyperparameter sequence in config cannot be empty")
        return value[0]
    return value


class Recommender:
    """User-based Collaborative Filtering recommender on co-rated items."""

    def __init__(
        self,
        similarity: str | None = None,
        min_common_ratings: int | None = None,
        n_neighbors: int | None = None,
    ) -> None:
        self._init_similarity = similarity
        self._init_min_common_ratings = min_common_ratings
        self._init_n_neighbors = n_neighbors

        self._fitted = False
        self.similarity: str = "pearson"
        self.min_common_ratings: int = 3
        self.n_neighbors: int = 20

        self._user_ids: np.ndarray = np.empty(0, dtype=np.int64)
        self._item_ids: np.ndarray = np.empty(0, dtype=np.int64)
        self._user_to_idx: dict[int, int] = {}
        self._item_to_idx: dict[int, int] = {}
        self._rating_matrix: csr_matrix = csr_matrix((0, 0), dtype=np.float64)
        self._neighbor_indices: list[np.ndarray] = []
        self._neighbor_weights: list[np.ndarray] = []

    def _resolve_hyperparameters(
        self, config: Mapping[str, Any] | None
    ) -> tuple[str, int, int]:
        cfg = _extract_user_cf_config(config)

        raw_similarity = (
            self._init_similarity
            if self._init_similarity is not None
            else _resolve_scalar(cfg.get("similarity"), "pearson")
        )
        similarity = str(raw_similarity).strip().lower()
        if similarity not in SUPPORTED_SIMILARITIES:
            raise ValueError(
                f"Unsupported similarity {raw_similarity!r}; expected one of {SUPPORTED_SIMILARITIES}"
            )

        raw_min_common = (
            self._init_min_common_ratings
            if self._init_min_common_ratings is not None
            else _resolve_scalar(cfg.get("min_common_ratings"), 3)
        )
        min_common_ratings = int(raw_min_common)
        if min_common_ratings < 1:
            raise ValueError("min_common_ratings must be >= 1")

        raw_neighbors = (
            self._init_n_neighbors
            if self._init_n_neighbors is not None
            else _resolve_scalar(cfg.get("n_neighbors", cfg.get("neighbors")), 20)
        )
        n_neighbors = int(raw_neighbors)
        if n_neighbors < 1:
            raise ValueError("n_neighbors must be >= 1")

        return similarity, min_common_ratings, n_neighbors

    def fit(
        self,
        fit_ratings: pd.DataFrame,
        movies: pd.DataFrame,
        config: Mapping[str, Any] | None,
    ) -> Recommender:
        """Fit user-user similarities and neighbor lists solely from ``fit_ratings``.

        ``movies`` is accepted for shared interface compatibility. Inputs are
        never mutated and refitting replaces all previous learned state.
        """
        del movies  # Metadata is not required for pure collaborative filtering.

        required_cols = ("userId", "movieId", "rating")
        missing = [col for col in required_cols if col not in fit_ratings.columns]
        if missing:
            raise ValueError(f"fit_ratings missing required columns: {missing}")

        similarity, min_common_ratings, n_neighbors = self._resolve_hyperparameters(config)
        self.similarity = similarity
        self.min_common_ratings = min_common_ratings
        self.n_neighbors = n_neighbors

        if fit_ratings.empty:
            self._user_ids = np.empty(0, dtype=np.int64)
            self._item_ids = np.empty(0, dtype=np.int64)
            self._user_to_idx = {}
            self._item_to_idx = {}
            self._rating_matrix = csr_matrix((0, 0), dtype=np.float64)
            self._neighbor_indices = []
            self._neighbor_weights = []
            self._fitted = True
            return self

        if fit_ratings.duplicated(subset=["userId", "movieId"]).any():
            raise ValueError("fit_ratings contains duplicate (userId, movieId) pairs")

        users_arr = fit_ratings["userId"].to_numpy(dtype=np.int64)
        items_arr = fit_ratings["movieId"].to_numpy(dtype=np.int64)
        ratings_arr = fit_ratings["rating"].to_numpy(dtype=np.float64)

        user_ids, user_idx = np.unique(users_arr, return_inverse=True)
        item_ids, item_idx = np.unique(items_arr, return_inverse=True)

        n_users = len(user_ids)
        n_items = len(item_ids)

        rating_matrix = csr_matrix(
            (ratings_arr, (user_idx, item_idx)),
            shape=(n_users, n_items),
            dtype=np.float64,
        )
        rating_matrix.sort_indices()

        binary_matrix = csr_matrix(
            (np.ones_like(ratings_arr, dtype=np.float64), (user_idx, item_idx)),
            shape=(n_users, n_items),
            dtype=np.float64,
        )
        squared_matrix = csr_matrix(
            (ratings_arr * ratings_arr, (user_idx, item_idx)),
            shape=(n_users, n_items),
            dtype=np.float64,
        )

        neighbor_indices, neighbor_weights = self._compute_top_neighbors(
            rating_matrix=rating_matrix,
            binary_matrix=binary_matrix,
            squared_matrix=squared_matrix,
            similarity=similarity,
            min_common_ratings=min_common_ratings,
            n_neighbors=n_neighbors,
        )

        self._user_ids = user_ids
        self._item_ids = item_ids
        self._user_to_idx = {int(uid): idx for idx, uid in enumerate(user_ids)}
        self._item_to_idx = {int(mid): idx for idx, mid in enumerate(item_ids)}
        self._rating_matrix = rating_matrix
        self._neighbor_indices = neighbor_indices
        self._neighbor_weights = neighbor_weights
        self._fitted = True
        return self

    @staticmethod
    def _compute_top_neighbors(
        rating_matrix: csr_matrix,
        binary_matrix: csr_matrix,
        squared_matrix: csr_matrix,
        similarity: str,
        min_common_ratings: int,
        n_neighbors: int,
        block_size: int = 512,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Compute strictly positive top-N neighbors per user on co-rated items."""
        n_users = rating_matrix.shape[0]
        r_t = rating_matrix.T.tocsr()
        b_t = binary_matrix.T.tocsr()
        s_t = squared_matrix.T.tocsr()

        neighbor_indices: list[np.ndarray] = []
        neighbor_weights: list[np.ndarray] = []

        for start in range(0, n_users, block_size):
            end = min(start + block_size, n_users)
            r_blk = rating_matrix[start:end]
            b_blk = binary_matrix[start:end]
            s_blk = squared_matrix[start:end]

            common_blk = (b_blk @ b_t).toarray()
            dot_blk = (r_blk @ r_t).toarray()
            sq_u_blk = (s_blk @ b_t).toarray()
            sq_v_blk = (b_blk @ s_t).toarray()

            if similarity == "cosine":
                denom_sq = np.maximum(sq_u_blk, 0.0) * np.maximum(sq_v_blk, 0.0)
                eps_blk = _EPS * np.maximum(1.0, denom_sq)
                valid = (common_blk >= min_common_ratings) & (denom_sq > eps_blk)
                denom = np.sqrt(np.where(valid, denom_sq, 1.0))
                sim_blk = np.where(valid, dot_blk / denom, 0.0)
            else:
                sum_u_blk = (r_blk @ b_t).toarray()
                sum_v_blk = (b_blk @ r_t).toarray()
                safe_common = np.where(common_blk > 0.0, common_blk, 1.0)
                inv_common = np.where(common_blk > 0.0, 1.0 / safe_common, 0.0)

                cov_blk = dot_blk - (sum_u_blk * sum_v_blk) * inv_common
                var_u_blk = sq_u_blk - (sum_u_blk * sum_u_blk) * inv_common
                var_v_blk = sq_v_blk - (sum_v_blk * sum_v_blk) * inv_common

                eps_u = _EPS * np.maximum(1.0, sq_u_blk)
                eps_v = _EPS * np.maximum(1.0, sq_v_blk)
                valid = (
                    (common_blk >= min_common_ratings)
                    & (var_u_blk > eps_u)
                    & (var_v_blk > eps_v)
                )
                denom = np.sqrt(np.where(valid, var_u_blk * var_v_blk, 1.0))
                sim_blk = np.where(valid, cov_blk / denom, 0.0)

            sim_blk = np.clip(sim_blk, -1.0, 1.0)
            for local_row in range(end - start):
                global_user = start + local_row
                sim_blk[local_row, global_user] = 0.0
                row_sims = sim_blk[local_row]
                pos_idx = np.flatnonzero(row_sims > _EPS)
                if pos_idx.size == 0:
                    neighbor_indices.append(np.empty(0, dtype=np.int64))
                    neighbor_weights.append(np.empty(0, dtype=np.float64))
                    continue

                pos_weights = row_sims[pos_idx]
                # pos_idx is sorted by ascending userId; mergesort breaks ties stably.
                top_order = np.argsort(-pos_weights, kind="mergesort")[:n_neighbors]
                neighbor_indices.append(pos_idx[top_order])
                neighbor_weights.append(pos_weights[top_order])

        return neighbor_indices, neighbor_weights

    def get_neighbors(self, user_id: int) -> list[tuple[int, float]]:
        """Return the learned ``(neighbor_user_id, similarity)`` list for ``user_id``."""
        if not self._fitted:
            raise RuntimeError("Call fit before inspecting neighbors")
        u_idx = self._user_to_idx.get(int(user_id))
        if u_idx is None:
            return []
        nbr_idx = self._neighbor_indices[u_idx]
        nbr_w = self._neighbor_weights[u_idx]
        return [
            (int(self._user_ids[idx]), float(weight))
            for idx, weight in zip(nbr_idx.tolist(), nbr_w.tolist())
        ]

    def recommend(
        self, user_id: int, candidates: Iterable[int], top_k: int = 10
    ) -> list[tuple[int, float]]:
        """Return up to ``top_k`` scored ``(movie_id, score)`` pairs from ``candidates``.

        Only candidates rated by at least one positive top-N neighbor are scored
        and returned (no fallback is applied here). Ties break by ascending
        ``movieId``.
        """
        if not self._fitted:
            raise RuntimeError("Call fit before recommend")
        if top_k < 0:
            raise ValueError("top_k must be non-negative")
        if top_k == 0:
            return []

        u_idx = self._user_to_idx.get(int(user_id))
        if u_idx is None:
            return []

        nbr_idx = self._neighbor_indices[u_idx]
        nbr_w = self._neighbor_weights[u_idx]
        if nbr_idx.size == 0:
            return []

        unique_candidates = sorted({int(mid) for mid in candidates})
        if not unique_candidates:
            return []

        mapped_mids: list[int] = []
        mapped_cols: list[int] = []
        for mid in unique_candidates:
            col = self._item_to_idx.get(mid)
            if col is not None:
                mapped_mids.append(mid)
                mapped_cols.append(col)

        if not mapped_cols:
            return []

        sub_rows = self._rating_matrix[nbr_idx]
        if sub_rows.nnz == 0:
            return []

        row_weights = np.repeat(nbr_w, np.diff(sub_rows.indptr))
        n_items = len(self._item_ids)
        weighted_sum = np.bincount(
            sub_rows.indices, weights=row_weights * sub_rows.data, minlength=n_items
        )
        weight_sum = np.bincount(
            sub_rows.indices, weights=row_weights, minlength=n_items
        )

        cols_arr = np.asarray(mapped_cols, dtype=np.int64)
        cand_weights = weight_sum[cols_arr]
        valid_mask = cand_weights > 0.0
        if not np.any(valid_mask):
            return []

        valid_cols = cols_arr[valid_mask]
        valid_scores = weighted_sum[valid_cols] / cand_weights[valid_mask]
        mids_arr = np.asarray(mapped_mids, dtype=np.int64)[valid_mask]

        scored = [
            (int(mid), float(score))
            for mid, score in zip(mids_arr.tolist(), valid_scores.tolist())
        ]
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[:top_k]
