"""R3: Shared wrapper — candidate check, dedup, popularity fallback, evaluation, artifacts.

Protocol v1.0 §2 and §6. Every model module only implements
``fit(fit_ratings, movies, config)`` and ``recommend(user_id, candidates, top_k)``.
This runner owns the holdout: models never see validation/test ratings.

Typical use from a ``scripts/0X_run_<model>.py``::

    stage = build_stage(train, validation, config, "validation")
    result = evaluate_model(lambda: MyRecommender(...), "content", train, movies, stage, config)
    write_artifacts(result_val, result_test, out_dir, run_info)
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import platform
import subprocess
import time
from typing import Any

import pandas as pd

from recsys.common.baseline import Recommender as PopularityRecommender
from recsys.common.evaluation import (
    EvaluationStage,
    per_user_metrics,
    summarize,
)

logger = logging.getLogger(__name__)

PREDICTION_COLUMNS = ["model", "split", "userId", "rank", "movieId", "score", "source"]
GRID_COLUMNS = [
    "config_id", "recall_at_10", "precision_at_10", "hit_rate_at_10",
    "raw_user_coverage", "fit_seconds",
]


# ---------------------------------------------------------------------------
# Wrapper: validate model output and add fallback (§2)
# ---------------------------------------------------------------------------
def finalize_recommendations(
    model_items: Sequence[tuple[int, float]],
    candidates: set[int],
    fallback_ranked: Sequence[tuple[int, float]],
    top_k: int = 10,
    log: dict[str, int] | None = None,
) -> list[tuple[int, float, str]]:
    """Return exactly ``top_k`` (movieId, score, source) rows when enough candidates exist.

    1. Keep the model order; drop items that are not candidates (seen / unknown).
    2. Drop duplicates (first occurrence wins).
    3. Fill the remaining slots with popularity items not yet in the list,
       tagged ``source='fallback'``.
    """
    log = log if log is not None else {}
    out: list[tuple[int, float, str]] = []
    used: set[int] = set()
    for movie_id, score in model_items:
        movie_id = int(movie_id)
        if movie_id not in candidates:
            log["dropped_not_candidate"] = log.get("dropped_not_candidate", 0) + 1
            continue
        if movie_id in used:
            log["dropped_duplicate"] = log.get("dropped_duplicate", 0) + 1
            continue
        out.append((movie_id, float(score), "model"))
        used.add(movie_id)
        if len(out) == top_k:
            return out
    for movie_id, score in fallback_ranked:
        movie_id = int(movie_id)
        if movie_id in used or movie_id not in candidates:
            continue
        out.append((movie_id, float(score), "fallback"))
        used.add(movie_id)
        if len(out) == top_k:
            break
    return out


@dataclass
class ModelRun:
    model: str
    split: str
    predictions: pd.DataFrame
    per_user: pd.DataFrame
    summary: pd.DataFrame
    fit_seconds: float
    recommend_seconds: float
    wrapper_log: dict[str, int] = field(default_factory=dict)

    def metric(self, name: str, k: int = 10) -> float:
        row = self.summary.loc[self.summary["k"] == k].iloc[0]
        return float(row[name])


def evaluate_model(
    model_factory: Callable[[], Any],
    model_name: str,
    fit_ratings: pd.DataFrame,
    movies: pd.DataFrame,
    stage: EvaluationStage,
    config: Mapping[str, Any],
    top_k: int = 10,
) -> ModelRun:
    """Fit a fresh model on ``fit_ratings`` and evaluate it on ``stage``'s cohort."""
    ks = sorted(int(k) for k in config["evaluation"]["top_k"])
    top_k = max(top_k, max(ks))

    baseline = PopularityRecommender().fit(fit_ratings, movies, config)
    is_baseline = model_name == "popularity"

    t0 = time.perf_counter()
    model = model_factory()
    model.fit(fit_ratings, movies, config)
    fit_seconds = time.perf_counter() - t0

    rows = []
    wrapper_log: dict[str, int] = {}
    recommend_seconds = 0.0
    for user_id in stage.cohort:
        # Fix review #1: freeze the candidate set BEFORE calling the model and hand the
        # model its own copy, so a model that mutates the list in place cannot make
        # already-rated movies pass the check below.
        candidates = tuple(stage.candidates(user_id))
        candidate_set = frozenset(candidates)
        t1 = time.perf_counter()
        items = list(model.recommend(user_id, list(candidates), top_k=top_k))
        recommend_seconds += time.perf_counter() - t1
        fallback = [] if is_baseline else baseline.recommend(
            user_id, list(candidates), top_k=top_k + len(items)
        )
        final = finalize_recommendations(items, candidate_set, fallback, top_k, wrapper_log)
        for rank, (movie_id, score, source) in enumerate(final, start=1):
            rows.append((model_name, stage.split, user_id, rank, movie_id, score, source))
    if wrapper_log:
        logger.warning("%s/%s wrapper log: %s", model_name, stage.split, wrapper_log)

    predictions = pd.DataFrame(rows, columns=PREDICTION_COLUMNS)
    per_user = per_user_metrics(predictions, stage, model_name, ks)
    summary = summarize(
        predictions, per_user, stage, model_name, fit_seconds, recommend_seconds, ks
    )
    return ModelRun(
        model_name, stage.split, predictions, per_user, summary,
        fit_seconds, recommend_seconds, wrapper_log,
    )


# ---------------------------------------------------------------------------
# Validation grid (§1: select by macro Recall@10; ties keep the earlier = simpler config)
# ---------------------------------------------------------------------------
def run_validation_grid(
    grid: Sequence[tuple[str, Callable[[], Any]]],
    model_name: str,
    fit_ratings: pd.DataFrame,
    movies: pd.DataFrame,
    stage: EvaluationStage,
    config: Mapping[str, Any],
) -> tuple[pd.DataFrame, str, ModelRun]:
    """Evaluate every (config_id, factory) on validation. Order ``grid`` simple → complex."""
    if stage.split != "validation":
        raise ValueError("The grid must only be run on the validation stage")
    if not grid:
        raise ValueError("Empty grid")
    # Fix review #3: an empty cohort makes every metric NaN -> never select, never go to test.
    if not stage.cohort:
        raise ValueError("Validation cohort is empty; cannot select a configuration")
    rows, best_id, best_run = [], None, None
    for config_id, factory in grid:
        run = evaluate_model(factory, model_name, fit_ratings, movies, stage, config)
        recall = run.metric("recall")
        rows.append({
            "config_id": config_id,
            "recall_at_10": recall,
            "precision_at_10": run.metric("precision"),
            "hit_rate_at_10": run.metric("hit_rate"),
            "raw_user_coverage": run.metric("raw_user_coverage"),
            "fit_seconds": round(run.fit_seconds, 4),
        })
        logger.info("%s %s recall@10=%.4f", model_name, config_id, recall)
        if math.isnan(recall):
            logger.warning("%s %s has NaN recall@10; excluded from selection", model_name, config_id)
            continue
        if best_run is None or recall > best_run.metric("recall"):
            best_id, best_run = config_id, run
    if best_run is None:
        raise ValueError("No configuration has a valid (non-NaN) validation Recall@10")
    return pd.DataFrame(rows, columns=GRID_COLUMNS), best_id, best_run


# ---------------------------------------------------------------------------
# Artifacts (§6)
# ---------------------------------------------------------------------------
def git_commit(root: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def environment_info() -> dict[str, str]:
    import numpy, sklearn  # noqa: E401  (versions only)
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "pandas": pd.__version__,
        "numpy": numpy.__version__,
        "scikit_learn": sklearn.__version__,
    }


def build_run_info(
    config: Mapping[str, Any],
    manifest: Mapping[str, Any] | None,
    stages: Sequence[EvaluationStage],
    selected_params: Mapping[str, Any],
    root: Path,
    status: str = "completed",
) -> dict[str, Any]:
    hashes = (manifest or {}).get("hashes", {})
    # Fix review #2: config and data manifest must describe the same protocol/dataset;
    # refuse to write a run.json that silently picks one of two conflicting versions.
    protocol_version = str(config["protocol_version"])
    dataset_version = str(config["dataset"]["version"])
    if manifest:
        for key, expected in (("protocol_version", protocol_version),
                              ("dataset_version", dataset_version)):
            found = manifest.get(key)
            if found is not None and str(found) != expected:
                raise ValueError(
                    f"{key} mismatch: config={expected!r}, data manifest={found!r}. "
                    "Re-run 00_prepare_data.py or fix the config."
                )
    return {
        "seed": config.get("seed"),
        "protocol_version": protocol_version,
        "config": {
            "evaluation": config.get("evaluation"),
            "split": config.get("split"),
            "selected_params": dict(selected_params),
        },
        "dataset": {
            "name": (manifest or {}).get("dataset_name", config["dataset"]["name"]),
            "version": dataset_version,
            "zip_sha256": hashes.get("zip_sha256"),
        },
        "split_hashes": {
            name: hashes.get(f"{name}_csv_sha256") for name in ("train", "validation", "test")
        },
        "cohort": {
            s.split: {"hash": s.cohort_hash, **s.stats} for s in stages
        },
        "commit": git_commit(root),
        "environment": environment_info(),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": status,
    }


def write_artifacts(
    runs: Sequence[ModelRun],
    out_dir: Path,
    run_info: Mapping[str, Any],
    validation_grid: pd.DataFrame | None = None,
) -> None:
    """Write predictions/per_user_metrics/summary (all splits stacked), grid and run.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat([r.predictions for r in runs]).to_csv(out_dir / "predictions.csv", index=False)
    pd.concat([r.per_user for r in runs]).to_csv(out_dir / "per_user_metrics.csv", index=False)
    pd.concat([r.summary for r in runs]).to_csv(out_dir / "summary.csv", index=False)
    if validation_grid is not None:
        validation_grid.to_csv(out_dir / "validation_grid.csv", index=False)
    info = dict(run_info)
    info["wrapper_log"] = {r.split: r.wrapper_log for r in runs}
    with (out_dir / "run.json").open("w", encoding="utf-8") as fh:
        json.dump(info, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
