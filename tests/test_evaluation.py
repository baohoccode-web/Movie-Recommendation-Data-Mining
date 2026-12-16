"""R3 — Evaluator/runner tests: hand-calculated metrics, candidates, cohort, fallback."""

import hashlib

import pandas as pd
import pytest

from recsys.common.evaluation import (
    build_stage,
    cohort_hash,
    hit_rate_at_k,
    ndcg_at_k,
    per_user_metrics,
    precision_at_k,
    recall_at_k,
)
from recsys.common.runner import evaluate_model, finalize_recommendations

CONFIG = {
    "seed": 42,
    "evaluation": {"relevance_threshold": 4.0, "top_k": [5, 10], "min_candidates": 2},
}


def ratings(rows):
    return pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])


# ---------------- metrics computed by hand ----------------
def test_metrics_hand_calculated():
    rec = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    rel = {20, 90, 999}  # 999 is never recommended
    assert precision_at_k(rec, rel, 5) == pytest.approx(1 / 5)
    assert precision_at_k(rec, rel, 10) == pytest.approx(2 / 10)
    assert recall_at_k(rec, rel, 5) == pytest.approx(1 / 3)
    assert recall_at_k(rec, rel, 10) == pytest.approx(2 / 3)
    assert hit_rate_at_k(rec, rel, 5) == 1.0
    assert hit_rate_at_k(rec, {999}, 10) == 0.0
    # DCG = 1/log2(3) + 1/log2(10)  (ranks 2 and 9); IDCG = 1 + 1/log2(3) + 1/log2(4)
    import math
    expected = (1 / math.log2(3) + 1 / math.log2(10)) / (1 + 1 / math.log2(3) + 0.5)
    assert ndcg_at_k(rec, rel, 10) == pytest.approx(expected)


def test_cohort_hash_rule():
    expected = hashlib.sha256(b"2\n10\n33\n").hexdigest()
    assert cohort_hash([33, 2, 10]) == expected


# ---------------- candidates, ground truth, cohort ----------------
@pytest.fixture
def stage_data():
    fit = ratings([
        (1, 1, 5.0, 1), (1, 2, 2.0, 2),            # user 1 saw 1 (liked) and 2 (disliked)
        (2, 1, 4.0, 1), (2, 3, 4.0, 2), (2, 4, 5.0, 3),
        (3, 1, 1.0, 1), (3, 2, 1.0, 2), (3, 3, 1.0, 3), (3, 4, 1.0, 4),  # sees whole catalog
    ])
    hold = ratings([
        (1, 3, 4.5, 9), (1, 4, 3.0, 9), (1, 77, 5.0, 9),  # 77 not in fit catalog
        (2, 2, 2.0, 9),                                   # no relevant item
        (3, 99, 5.0, 9),
        (4, 1, 5.0, 9),                                   # no fit history
    ])
    return fit, hold


def test_candidates_exclude_all_seen_items(stage_data):
    fit, hold = stage_data
    st = build_stage(fit, hold, CONFIG, "validation")
    assert st.candidates(1) == [3, 4]  # low-rated movie 2 is also excluded
    assert list(st.catalog) == [1, 2, 3, 4]


def test_ground_truth_and_cohort(stage_data):
    fit, hold = stage_data
    st = build_stage(fit, hold, CONFIG, "validation")
    assert st.ground_truth[1] == {3}  # 4 not relevant, 77 outside catalog
    assert st.cohort == [1]
    assert st.stats["n_relevant_outside_fit_catalog"] == 2  # 77 and 99
    assert st.stats["dropped_users"] == {
        "no_fit_history": 1, "no_relevant_candidate": 2, "too_few_candidates": 0,
    }


def test_split_name_is_checked(stage_data):
    fit, hold = stage_data
    with pytest.raises(ValueError):
        build_stage(fit, hold, CONFIG, "train")


# ---------------- wrapper / fallback ----------------
def test_fallback_fills_without_duplicates_or_seen():
    candidates = {1, 2, 3, 4, 5}
    model = [(3, 0.9), (3, 0.8), (42, 0.7)]  # duplicate + non-candidate
    fallback = [(3, 10.0), (1, 9.0), (2, 8.0), (5, 7.0)]
    log = {}
    out = finalize_recommendations(model, candidates, fallback, top_k=4, log=log)
    assert [m for m, _, _ in out] == [3, 1, 2, 5]
    assert [s for _, _, s in out] == ["model", "fallback", "fallback", "fallback"]
    assert log == {"dropped_duplicate": 1, "dropped_not_candidate": 1}


class _EmptyModel:
    def fit(self, fit_ratings, movies, config):
        return self

    def recommend(self, user_id, candidates, top_k=10):
        return []


def test_runner_full_fallback_keeps_user(stage_data):
    fit, hold = stage_data
    st = build_stage(fit, hold, CONFIG, "validation")
    run = evaluate_model(_EmptyModel, "dummy", fit, pd.DataFrame(), st, CONFIG)
    preds = run.predictions
    assert set(preds["source"]) == {"fallback"}
    assert preds["userId"].unique().tolist() == [1]
    assert run.summary.loc[run.summary["k"] == 10, "raw_user_coverage"].item() == 0.0
    # popularity: movie 3 and 4 have 1 relevant count each → tie by movieId
    assert preds["movieId"].tolist() == [3, 4]


def test_per_user_metrics_top5_is_prefix_of_top10():
    st = build_stage(
        ratings([(1, m, 3.0, m) for m in range(1, 3)] + [(2, m, 5.0, m) for m in range(1, 13)]),
        ratings([(1, 12, 5.0, 99)]), CONFIG, "test",
    )
    preds = pd.DataFrame({
        "model": "x", "split": "test", "userId": 1, "rank": range(1, 11),
        "movieId": [3, 4, 5, 6, 7, 8, 9, 10, 11, 12], "score": 1.0, "source": "model",
    })
    pu = per_user_metrics(preds, st, "x")
    assert pu.loc[pu.k == 5, "hits"].item() == 0
    assert pu.loc[pu.k == 10, "hits"].item() == 1
    assert pu.loc[pu.k == 10, "recall"].item() == 1.0


# ---------------- review fixes (R1, PR review 2026-12-16) ----------------
class _MutatingModel:
    """Malicious model: rewrites the candidate list in place to include seen movies."""

    def fit(self, fit_ratings, movies, config):
        return self

    def recommend(self, user_id, candidates, top_k=10):
        candidates.clear()
        candidates.extend([1, 2, 3, 4])  # 1 and 2 were already rated by user 1
        return [(1, 9.0), (2, 8.0), (3, 7.0)]


def test_runner_rejects_seen_items_even_if_model_mutates_candidates(stage_data):
    fit, hold = stage_data
    st = build_stage(fit, hold, CONFIG, "validation")
    run = evaluate_model(_MutatingModel, "evil", fit, pd.DataFrame(), st, CONFIG)
    recs = run.predictions.loc[run.predictions["userId"] == 1, "movieId"].tolist()
    assert 1 not in recs and 2 not in recs
    assert recs == [3, 4]
    assert run.wrapper_log["dropped_not_candidate"] == 2
    assert st.candidates(1) == [3, 4]  # shared stage was not corrupted either


def test_run_info_rejects_protocol_mismatch(stage_data, tmp_path):
    from recsys.common.runner import build_run_info
    fit, hold = stage_data
    st = build_stage(fit, hold, CONFIG, "validation")
    cfg = {**CONFIG, "protocol_version": "1.0", "dataset": {"name": "x", "version": "v1"}}
    ok = build_run_info(cfg, {"protocol_version": "1.0", "dataset_version": "v1", "hashes": {}},
                        [st], {}, tmp_path)
    assert ok["protocol_version"] == "1.0"
    with pytest.raises(ValueError, match="protocol_version mismatch"):
        build_run_info(cfg, {"protocol_version": "0.2", "dataset_version": "v1", "hashes": {}},
                       [st], {}, tmp_path)
    with pytest.raises(ValueError, match="dataset_version mismatch"):
        build_run_info(cfg, {"protocol_version": "1.0", "dataset_version": "v2", "hashes": {}},
                       [st], {}, tmp_path)


def test_grid_refuses_empty_validation_cohort():
    from recsys.common.runner import run_validation_grid
    fit = ratings([(1, 1, 5.0, 1), (1, 2, 5.0, 2)])
    hold = ratings([(1, 1, 5.0, 3)])  # only an already-seen item -> nobody in cohort
    st = build_stage(fit, hold, CONFIG, "validation")
    assert st.cohort == []
    with pytest.raises(ValueError, match="cohort is empty"):
        run_validation_grid([("a", _EmptyModel), ("b", _EmptyModel)],
                            "dummy", fit, pd.DataFrame(), st, CONFIG)


def test_grid_skips_nan_recall(monkeypatch, stage_data):
    import recsys.common.runner as runner
    fit, hold = stage_data
    st = build_stage(fit, hold, CONFIG, "validation")
    real = runner.evaluate_model

    def fake(factory, name, *args, **kwargs):
        run = real(factory, name, *args, **kwargs)
        if factory is _MutatingModel:  # pretend the first config produced NaN
            run.summary["recall"] = float("nan")
        return run

    monkeypatch.setattr(runner, "evaluate_model", fake)
    grid_df, best_id, _ = runner.run_validation_grid(
        [("nan_first", _MutatingModel), ("ok", _EmptyModel)], "dummy", fit, pd.DataFrame(), st, CONFIG
    )
    assert best_id == "ok"
    assert len(grid_df) == 2  # NaN row is still reported in validation_grid.csv
