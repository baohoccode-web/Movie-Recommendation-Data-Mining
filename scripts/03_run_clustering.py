"""R3 — Run clustering: validation grid → lock config → refit on train+validation → test.

Usage (from repo root, after R2's data v1 exists):
    python scripts/03_run_clustering.py --config configs/config.yaml
Outputs: results/clustering/*.csv, run.json; figures/F2*.png
"""

from __future__ import annotations

import argparse
import logging

from _bootstrap import ROOT

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import silhouette_score  # noqa: E402

from recsys.clustering import Recommender, build_user_vectors, cluster_vectors  # noqa: E402
from recsys.common.data import load_config, load_processed_splits  # noqa: E402
from recsys.common.evaluation import build_stage  # noqa: E402
from recsys.common.runner import (  # noqa: E402
    build_run_info,
    evaluate_model,
    run_validation_grid,
    write_artifacts,
)

MODEL = "clustering"


def make_grid(config):
    """Simpler first: smaller k, then the algorithm order in config (tie → earlier wins)."""
    cfg = config["models"]["clustering"]
    grid = []
    for k in sorted(cfg["k"]):
        for algo in cfg["algorithms"]:
            grid.append((f"{algo}_k{k}", (algo, k)))
    return grid


def diagnostics(train, movies, config):
    """Elbow (K-means inertia) and silhouette for both algorithms, on train vectors only."""
    cfg = config["models"]["clustering"]
    vectors, _ = build_user_vectors(train, movies, config["evaluation"]["relevance_threshold"])
    X = vectors.loc[vectors.sum(axis=1) > 0].to_numpy()
    rows = []
    for k in sorted(cfg["k"]):
        for algo in cfg["algorithms"]:
            labels, est = cluster_vectors(X, algo, k, config["seed"], cfg["kmeans_n_init"])
            rows.append({
                "algorithm": algo, "k": k,
                "inertia": float(est.inertia_) if algo == "kmeans" else float("nan"),
                "silhouette": float(silhouette_score(X, labels)) if k > 1 else float("nan"),
            })
    return pd.DataFrame(rows)


def plot_f2(diag, profiles, fig_dir, best_id):
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    km = diag[diag["algorithm"] == "kmeans"]
    axes[0].plot(km["k"], km["inertia"], marker="o")
    axes[0].set(title="Elbow (K-means, train)", xlabel="k", ylabel="Inertia")
    for algo, g in diag.groupby("algorithm"):
        axes[1].plot(g["k"], g["silhouette"], marker="o", label=algo)
    axes[1].set(title="Silhouette (train)", xlabel="k", ylabel="Silhouette")
    axes[1].legend()
    fig.suptitle(f"F2a — chọn k; n_users={int(diag.attrs.get('n_users', 0))}")
    fig.tight_layout()
    fig.savefig(fig_dir / "F2a_elbow_silhouette.png", dpi=150)
    plt.close(fig)

    numeric = profiles.drop(columns=["top_genres"])
    fig, ax = plt.subplots(figsize=(12, 0.6 * len(numeric) + 2))
    im = ax.imshow(numeric.to_numpy(), aspect="auto", cmap="Blues")
    ax.set_xticks(range(len(numeric.columns)), numeric.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(numeric)), [f"cụm {c}" for c in numeric.index])
    fig.colorbar(im, ax=ax, label="Tỷ lệ thể loại trung bình")
    ax.set_title(f"F2b — hồ sơ cụm ({best_id}, fit = train+validation)")
    fig.tight_layout()
    fig.savefig(fig_dir / "F2b_cluster_profiles.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Run clustering recommender (R3)")
    parser.add_argument("--config", default=str(ROOT / "configs/config.yaml"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    config = load_config(args.config)
    movies, train, validation, test, manifest = load_processed_splits(
        ROOT / config["paths"]["processed"]
    )
    out_dir = ROOT / config["paths"]["results"] / MODEL
    fig_dir = ROOT / config["paths"]["figures"]

    # 1) Validation: fit = train, ground truth = validation. Never look at test here.
    val_stage = build_stage(train, validation, config, "validation")
    grid = [
        (cid, (lambda a=algo, k=k: Recommender(algorithm=a, k=k)))
        for cid, (algo, k) in make_grid(config)
    ]
    grid_df, best_id, val_run = run_validation_grid(grid, MODEL, train, movies, val_stage, config)
    algo, k = dict(make_grid(config))[best_id]
    print(f"Chosen on validation: {best_id} (recall@10={val_run.metric('recall'):.4f})")

    # 2) Test: refit with the locked config on train+validation, evaluate on test.
    fit_full = pd.concat([train, validation], ignore_index=True)
    test_stage = build_stage(fit_full, test, config, "test")
    test_run = evaluate_model(
        lambda: Recommender(algorithm=algo, k=k), MODEL, fit_full, movies, test_stage, config
    )

    run_info = build_run_info(
        config, manifest, [val_stage, test_stage],
        {"algorithm": algo, "k": k, "config_id": best_id}, ROOT,
    )
    write_artifacts([val_run, test_run], out_dir, run_info, grid_df)

    # 3) F2 + cluster tables for RQ3 / demo tab "Khai phá"
    diag = diagnostics(train, movies, config)
    diag.attrs["n_users"] = len(val_stage.seen)
    diag.to_csv(out_dir / "cluster_diagnostics.csv", index=False)
    final_model = Recommender(algorithm=algo, k=k).fit(fit_full, movies, config)
    final_model.cluster_sizes().to_csv(out_dir / "cluster_sizes.csv", index=False)
    profiles = final_model.cluster_profiles()
    profiles.to_csv(out_dir / "cluster_profiles.csv")
    plot_f2(diag, profiles, fig_dir, best_id)

    print(test_run.summary.to_string(index=False))
    print(f"Artifacts in {out_dir}; figures in {fig_dir}")


if __name__ == "__main__":
    main()
