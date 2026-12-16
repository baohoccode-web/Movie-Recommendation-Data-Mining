"""R3: Candidate set, ground truth, cohort, metrics and cohort hash.

Implements protocol v1.0 §2 (candidate/cohort) and §5 (metrics). This module is
model independent: it never calls a recommender and never reads files.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import math
from typing import Any

import numpy as np
import pandas as pd

PER_USER_COLUMNS = [
    "model", "split", "userId", "k", "n_relevant", "hits", "precision", "recall", "hit_rate",
]
SUMMARY_COLUMNS = [
    "model", "split", "k", "n_users", "precision", "recall", "hit_rate",
    "catalog_coverage", "fallback_rate", "raw_user_coverage", "fit_seconds", "recommend_seconds",
]


# ---------------------------------------------------------------------------
# Candidate set, ground truth and cohort (§2)
# ---------------------------------------------------------------------------
@dataclass
class EvaluationStage:
    """Everything the runner needs for one stage (validation or test).

    ``catalog``: every movieId that appears in fit (sorted ascending).
    ``seen``: movies each user rated in fit (any rating, high or low).
    ``ground_truth``: relevant holdout movies that are also candidates.
    ``cohort``: users kept for evaluation, ascending.
    """

    split: str
    catalog: np.ndarray
    seen: dict[int, set[int]]
    ground_truth: dict[int, set[int]]
    cohort: list[int]
    stats: dict[str, Any] = field(default_factory=dict)

    def candidates(self, user_id: int) -> list[int]:
        """Candidate movies of one user: fit catalog minus everything rated in fit."""
        seen = self.seen.get(int(user_id), set())
        return [int(m) for m in self.catalog if int(m) not in seen]

    @property
    def cohort_hash(self) -> str:
        return cohort_hash(self.cohort)


def build_stage(
    fit_ratings: pd.DataFrame,
    holdout_ratings: pd.DataFrame,
    config: Mapping[str, Any],
    split: str,
) -> EvaluationStage:
    """Build catalog, seen items, ground truth and cohort for one stage."""
    if split not in ("validation", "test"):
        raise ValueError("split must be 'validation' or 'test'")
    threshold = float(config["evaluation"]["relevance_threshold"])
    min_candidates = int(config["evaluation"]["min_candidates"])

    catalog = np.sort(fit_ratings["movieId"].astype("int64").unique())
    catalog_set = {int(m) for m in catalog}
    seen = {
        int(u): {int(m) for m in group}
        for u, group in fit_ratings.groupby("userId")["movieId"]
    }

    relevant = holdout_ratings.loc[
        holdout_ratings["rating"] >= threshold, ["userId", "movieId"]
    ]
    ground_truth: dict[int, set[int]] = {}
    n_relevant_outside_catalog = 0
    n_relevant_total = 0
    for u, group in relevant.groupby("userId")["movieId"]:
        u = int(u)
        items = {int(m) for m in group}
        n_relevant_total += len(items)
        n_relevant_outside_catalog += len(items - catalog_set)
        gt = (items & catalog_set) - seen.get(u, set())
        if gt:
            ground_truth[u] = gt

    cohort: list[int] = []
    dropped = {"no_fit_history": 0, "no_relevant_candidate": 0, "too_few_candidates": 0}
    all_users = sorted({int(u) for u in holdout_ratings["userId"].unique()} | set(seen))
    for u in all_users:
        if u not in seen:
            dropped["no_fit_history"] += 1
        elif u not in ground_truth:
            dropped["no_relevant_candidate"] += 1
        elif len(catalog) - len(seen[u]) < min_candidates:
            dropped["too_few_candidates"] += 1
        else:
            cohort.append(u)

    stats = {
        "split": split,
        "n_users_cohort": len(cohort),
        "n_catalog_items": int(len(catalog)),
        "n_relevant_holdout": n_relevant_total,
        "n_relevant_outside_fit_catalog": n_relevant_outside_catalog,
        "dropped_users": dropped,
    }
    return EvaluationStage(split, catalog, seen, ground_truth, cohort, stats)


def cohort_hash(user_ids: Iterable[int]) -> str:
    """SHA-256 of userIds sorted ascending, UTF-8, one per line, each ending in LF (§6)."""
    text = "".join(f"{int(u)}\n" for u in sorted(int(u) for u in user_ids))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Metrics (§5)
# ---------------------------------------------------------------------------
def precision_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float:
    return len(set(recommended[:k]) & relevant) / k


def recall_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float:
    if not relevant:
        raise ValueError("recall is undefined when the user has no relevant item")
    return len(set(recommended[:k]) & relevant) / len(relevant)


def hit_rate_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float:
    return 1.0 if set(recommended[:k]) & relevant else 0.0


def ndcg_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float:
    """Optional metric: binary relevance, IDCG over min(k, |relevant|) items."""
    dcg = sum(1.0 / math.log2(i + 2) for i, m in enumerate(recommended[:k]) if m in relevant)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    return dcg / idcg if idcg else 0.0


def per_user_metrics(
    predictions: pd.DataFrame,
    stage: EvaluationStage,
    model: str,
    ks: Sequence[int] = (5, 10),
) -> pd.DataFrame:
    """One row per (user, k). Top-5 = the first 5 ranks of the Top-10 list."""
    ordered = predictions.sort_values(["userId", "rank"])
    lists = {int(u): g["movieId"].astype(int).tolist() for u, g in ordered.groupby("userId")}
    rows = []
    for u in stage.cohort:
        rec = lists.get(u, [])
        gt = stage.ground_truth[u]
        for k in ks:
            hits = len(set(rec[:k]) & gt)
            rows.append({
                "model": model, "split": stage.split, "userId": u, "k": int(k),
                "n_relevant": len(gt), "hits": hits,
                "precision": hits / k, "recall": hits / len(gt),
                "hit_rate": 1.0 if hits else 0.0,
            })
    return pd.DataFrame(rows, columns=PER_USER_COLUMNS)


def summarize(
    predictions: pd.DataFrame,
    per_user: pd.DataFrame,
    stage: EvaluationStage,
    model: str,
    fit_seconds: float,
    recommend_seconds: float,
    ks: Sequence[int] = (5, 10),
) -> pd.DataFrame:
    """Macro-average per K, plus coverage and fallback rate over the top-K positions."""
    rows = []
    n_catalog = len(stage.catalog)
    for k in ks:
        pu = per_user.loc[per_user["k"] == k]
        top = predictions.loc[predictions["rank"] <= k]
        n_positions = len(top)
        model_rows = top.loc[top["source"] == "model"]
        rows.append({
            "model": model, "split": stage.split, "k": int(k), "n_users": int(len(pu)),
            "precision": float(pu["precision"].mean()) if len(pu) else float("nan"),
            "recall": float(pu["recall"].mean()) if len(pu) else float("nan"),
            "hit_rate": float(pu["hit_rate"].mean()) if len(pu) else float("nan"),
            "catalog_coverage": top["movieId"].nunique() / n_catalog if n_catalog else 0.0,
            "fallback_rate": float((top["source"] == "fallback").sum() / n_positions)
            if n_positions else 0.0,
            "raw_user_coverage": model_rows["userId"].nunique() / len(stage.cohort)
            if stage.cohort else 0.0,
            "fit_seconds": round(float(fit_seconds), 4),
            "recommend_seconds": round(float(recommend_seconds), 4),
        })
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
