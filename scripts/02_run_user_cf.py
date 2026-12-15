"""R2 — Standalone User-based CF validation runner (pre-evaluator integration).

Runs User-based CF on the ``train -> validation`` split according to
``docs/03_analysis_protocol.md`` v1.0 (§2–§5), supplementing missing slots with
the shared popularity baseline (``source=fallback``) for Week 2 verification.
Does not read ``test.csv`` or write official benchmark artifacts (those will
use R3's shared evaluator/runner in Week 3).
"""

from __future__ import annotations

import argparse
from time import perf_counter
from typing import Any

import pandas as pd

from _bootstrap import ROOT
from recsys.common.baseline import Recommender as PopularityBaseline
from recsys.common.data import load_config, load_processed_splits
from recsys.user_cf import Recommender as UserCFRecommender


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run User-based CF validation check on Data v1 (train -> validation)."
    )
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs/config.yaml"),
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--similarity",
        default="all",
        choices=["all", "pearson", "cosine"],
        help="Similarity metric to run ('all' runs every value in config).",
    )
    parser.add_argument(
        "--neighbors",
        type=int,
        default=None,
        help="Optional single neighbor count N (default runs all values in config).",
    )
    return parser.parse_args()


def _build_validation_cohort(
    fit_ratings: pd.DataFrame,
    val_ratings: pd.DataFrame,
    relevance_threshold: float,
    min_candidates: int,
) -> tuple[list[int], dict[int, list[int]], dict[int, set[int]], int]:
    """Construct protocol §2 candidate sets and cohort for validation."""
    fit_catalog = sorted(fit_ratings["movieId"].unique().tolist())
    fit_catalog_set = set(fit_catalog)

    seen_by_user: dict[int, set[int]] = {
        int(uid): set(group["movieId"].tolist())
        for uid, group in fit_ratings.groupby("userId", sort=False)
    }
    val_rel = val_ratings.loc[val_ratings["rating"] >= relevance_threshold]
    rel_by_user: dict[int, set[int]] = {
        int(uid): set(group["movieId"].tolist())
        for uid, group in val_rel.groupby("userId", sort=False)
    }

    cohort_users: list[int] = []
    candidates_by_user: dict[int, list[int]] = {}
    ground_truth_by_user: dict[int, set[int]] = {}

    for uid in sorted(seen_by_user):
        seen = seen_by_user[uid]
        candidates = [mid for mid in fit_catalog if mid not in seen]
        if len(candidates) < min_candidates:
            continue
        gt = rel_by_user.get(uid, set()) & fit_catalog_set - seen
        if not gt:
            continue
        cohort_users.append(uid)
        candidates_by_user[uid] = candidates
        ground_truth_by_user[uid] = gt

    return cohort_users, candidates_by_user, ground_truth_by_user, len(fit_catalog)


def _evaluate_one(
    fit_ratings: pd.DataFrame,
    movies: pd.DataFrame,
    config: dict[str, Any],
    similarity: str,
    min_common_ratings: int,
    n_neighbors: int,
    baseline: PopularityBaseline,
    cohort_users: list[int],
    candidates_by_user: dict[int, list[int]],
    ground_truth_by_user: dict[int, set[int]],
    catalog_size: int,
    top_k_max: int = 10,
) -> dict[str, Any]:
    """Fit User-CF and evaluate Top-5 / Top-10 metrics on the validation cohort."""
    model = UserCFRecommender(
        similarity=similarity,
        min_common_ratings=min_common_ratings,
        n_neighbors=n_neighbors,
    )
    t0 = perf_counter()
    model.fit(fit_ratings, movies, config)
    fit_seconds = perf_counter() - t0

    t1 = perf_counter()
    raw_recs_by_user = {
        uid: model.recommend(uid, candidates_by_user[uid], top_k=top_k_max)
        for uid in cohort_users
    }
    recommend_seconds = perf_counter() - t1

    recall_5_sum = 0.0
    recall_10_sum = 0.0
    precision_10_sum = 0.0
    hit_10_sum = 0.0
    users_with_model_rec = 0
    fallback_slots = 0
    total_slots = 0
    recommended_items: set[int] = set()

    for uid in cohort_users:
        raw_items = raw_recs_by_user[uid]
        if raw_items:
            users_with_model_rec += 1
        final_ids = [mid for mid, _ in raw_items]
        used = set(final_ids)

        if len(final_ids) < top_k_max:
            missing_needed = top_k_max - len(final_ids)
            remaining_cands = [mid for mid in candidates_by_user[uid] if mid not in used]
            fb_items = baseline.recommend(uid, remaining_cands, top_k=missing_needed)
            fallback_slots += len(fb_items)
            final_ids.extend(mid for mid, _ in fb_items)

        final_ids = final_ids[:top_k_max]
        total_slots += len(final_ids)
        recommended_items.update(final_ids)

        gt = ground_truth_by_user[uid]
        hits_5 = sum(1 for mid in final_ids[:5] if mid in gt)
        hits_10 = sum(1 for mid in final_ids if mid in gt)
        recall_5_sum += hits_5 / len(gt)
        recall_10_sum += hits_10 / len(gt)
        precision_10_sum += hits_10 / 10.0
        hit_10_sum += 1.0 if hits_10 > 0 else 0.0

    n_users = len(cohort_users)
    return {
        "config_id": f"{similarity}_k{n_neighbors}",
        "similarity": similarity,
        "neighbors": n_neighbors,
        "n_users": n_users,
        "recall_at_5": round(recall_5_sum / n_users, 6),
        "recall_at_10": round(recall_10_sum / n_users, 6),
        "precision_at_10": round(precision_10_sum / n_users, 6),
        "hit_rate_at_10": round(hit_10_sum / n_users, 6),
        "raw_user_coverage": round(users_with_model_rec / n_users, 6),
        "fallback_rate": round(fallback_slots / total_slots, 6) if total_slots else 1.0,
        "catalog_coverage": round(len(recommended_items) / catalog_size, 6),
        "fit_seconds": round(fit_seconds, 4),
        "recommend_seconds": round(recommend_seconds, 4),
    }


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    processed_dir = ROOT / config["paths"]["processed"]
    movies, train_df, val_df, _, manifest = load_processed_splits(processed_dir)

    eval_cfg = config["evaluation"]
    cf_cfg = config["models"]["user_cf"]
    min_common = int(cf_cfg["min_common_ratings"])

    similarities = (
        list(cf_cfg["similarity"])
        if args.similarity == "all"
        else [args.similarity]
    )
    neighbors_list = (
        list(cf_cfg["neighbors"])
        if args.neighbors is None
        else [args.neighbors]
    )

    cohort_users, cands_by_u, gt_by_u, catalog_size = _build_validation_cohort(
        fit_ratings=train_df,
        val_ratings=val_df,
        relevance_threshold=float(eval_cfg["relevance_threshold"]),
        min_candidates=int(eval_cfg["min_candidates"]),
    )

    baseline = PopularityBaseline().fit(train_df, movies, config)

    rows = [
        _evaluate_one(
            fit_ratings=train_df,
            movies=movies,
            config=config,
            similarity=str(sim),
            min_common_ratings=min_common,
            n_neighbors=int(n_nbr),
            baseline=baseline,
            cohort_users=cohort_users,
            candidates_by_user=cands_by_u,
            ground_truth_by_user=gt_by_u,
            catalog_size=catalog_size,
        )
        for sim in similarities
        for n_nbr in neighbors_list
    ]
    results_df = pd.DataFrame(rows).sort_values(
        by=["recall_at_10", "neighbors", "similarity"],
        ascending=[False, True, True],
        kind="mergesort",
    )

    print(
        f"User-CF Validation Check | dataset={manifest['dataset_version']} "
        f"| cohort_users={len(cohort_users)} | catalog={catalog_size} "
        f"| min_common={min_common}"
    )
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
