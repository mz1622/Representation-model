"""Compare twelve unsupervised UMAP layouts on one frozen GFRP cohort."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from sklearn.manifold import trustworthiness
from sklearn.metrics import pairwise_distances, silhouette_score
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits
import torch
import umap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from foodcomp.dependency_mask_analysis_v1 import extract_food_embeddings, load_dependency_model
from foodcomp.research_dependency_mask_v1 import attach_complete_test
from foodcomp.research_no_foodname_v1 import numeric_only_training_view
from foodcomp.research_r0 import ResearchData, digest, write_json

METHOD = "V5+GFRP · first forward"
SEED = 20261115
NEIGHBORS = (10, 15, 30, 50)
MIN_DISTANCES = (0.0, 0.02, 0.05)
CATEGORIES = (
    ("Grains & starchy staples", "#4477AA"),
    ("Vegetables, legumes & nuts", "#228833"),
    ("Fruit & juices", "#CCBB44"),
    ("Meat, fish & eggs", "#EE6677"),
    ("Dairy & milk", "#66CCEE"),
    ("Sugars & fats", "#AA3377"),
)
FIXED = dict(n_components=2, metric="euclidean", random_state=SEED,
             n_jobs=1, low_memory=True, spread=1.0, repulsion_strength=1.0,
             negative_sample_rate=5, init="spectral", n_epochs=None, learning_rate=1.0)


def array_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def ovr_silhouettes(distances, labels):
    return np.asarray([silhouette_score(distances, labels == category, metric="precomputed")
                       for category, _ in CATEGORIES])


def neighbor_purity(values, labels, k=15):
    # X=None explicitly excludes each sample itself, including duplicate-vector ties.
    neighbors = NearestNeighbors(n_neighbors=k, n_jobs=1).fit(values).kneighbors(return_distance=False)
    purity = (labels[neighbors] == labels[:, None]).mean(axis=1)
    category_scores = np.asarray([purity[labels == category].mean() for category, _ in CATEGORIES])
    return float(category_scores.mean()), category_scores


def draw(ax, xy, labels):
    order = np.random.default_rng(SEED + 100).permutation(len(labels))
    colors = {category: color for category, color in CATEGORIES}
    ax.scatter(xy[order, 0], xy[order, 1], c=[colors[label] for label in labels[order]],
               s=5, alpha=0.78, linewidths=0, rasterized=True)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.set_xlabel("UMAP 1", fontsize=8)
    ax.set_ylabel("UMAP 2", fontsize=8)


def save(fig, path):
    fig.savefig(path.with_suffix(".pdf"), dpi=300)
    fig.savefig(path.with_suffix(".png"), dpi=220)
    plt.close(fig)


def legend(fig, labels, y=0.025):
    handles = [Line2D([], [], linestyle="", marker="o", color=color, markersize=5,
                      label=f"{category} (n={np.count_nonzero(labels == category)})")
               for category, color in CATEGORIES]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, y), fontsize=9, columnspacing=1.5)


def plot_grid(coordinates, records, labels, directory):
    fig, axes = plt.subplots(4, 3, figsize=(15, 18), facecolor="white")
    indexed = {(r["n_neighbors"], r["min_dist"]): r for r in records}
    for row, neighbors in enumerate(NEIGHBORS):
        for col, distance in enumerate(MIN_DISTANCES):
            key = neighbors, distance
            ax = axes[row, col]
            draw(ax, coordinates[key], labels)
            result = indexed[key]
            original = "  [current]" if key == (30, 0.05) else ""
            ax.set_title(f"n_neighbors = {neighbors}  |  min_dist = {distance:g}{original}",
                         loc="left", fontsize=11, weight="semibold", pad=23)
            ax.text(0, 1.025, f"2D OVR silhouette {result['mean_ovr_silhouette_2d']:.4f}"
                    f"   |   Macro neighbor purity {result['macro_neighbor_purity_15_2d']:.3f}",
                    transform=ax.transAxes, fontsize=8, color="#52606D")
    fig.suptitle("GFRP UMAP: the same 1,634 profiles across 12 parameter settings",
                 fontsize=18, weight="semibold", y=0.988)
    fig.text(0.5, 0.963, "Fixed checkpoint and FOOD representation | L2 normalization | "
             "Euclidean distance | Seed 20261115 | Food labels used only for colour and evaluation",
             ha="center", fontsize=10, color="#52606D")
    legend(fig, labels)
    fig.subplots_adjust(left=0.045, right=0.985, bottom=0.085, top=0.92, hspace=0.38, wspace=0.16)
    save(fig, directory / "gfrp_umap_12_settings")
    # Three rows per contact sheet make the twelve panels readable on smaller screens.
    for offset, subset in enumerate((NEIGHBORS[:2], NEIGHBORS[2:]), 1):
        fig, axes = plt.subplots(2, 3, figsize=(15, 9), facecolor="white")
        for r, neighbors in enumerate(subset):
            for c, distance in enumerate(MIN_DISTANCES):
                draw(axes[r, c], coordinates[neighbors, distance], labels)
                axes[r, c].set_title(f"n_neighbors = {neighbors}  |  min_dist = {distance:g}",
                                    loc="left", fontsize=11, pad=12)
        fig.suptitle(f"GFRP UMAP parameter comparison {offset}/2", fontsize=17, y=0.985)
        legend(fig, labels, y=0.015)
        fig.subplots_adjust(left=0.045, right=0.985, top=0.92, bottom=0.13, hspace=0.23, wspace=0.16)
        save(fig, directory / f"gfrp_umap_settings_part_{offset}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "frozen-data-dir", "split-path", "policy-manifest", "checkpoint",
                 "reference-dir", "output-dir", "figure-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists() or args.figure_dir.exists():
        raise FileExistsError("Use new versioned output and figure directories")
    reference_path = args.reference_dir / "manifest.json"
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    hashes = {"data_sha256": digest(args.data_dir / "manifest.json"),
              "split_sha256": digest(args.split_path), "mask_sha256": digest(args.policy_manifest),
              "gfrp_checkpoint_sha256": digest(args.checkpoint)}
    if reference["status"] != "complete" or any(reference[key] != value for key, value in hashes.items()):
        raise ValueError("The source cohort and supplied checkpoint or data do not match")
    points_path = args.reference_dir / "umap_coordinates.csv.gz"
    points = pd.read_csv(points_path)
    cohort = points[points.method.eq(METHOD)].reset_index(drop=True)
    rows = cohort.profile_index.to_numpy(dtype=np.int64)
    labels = cohort.category.to_numpy(dtype=str)
    counts = {category: int(np.count_nonzero(labels == category)) for category, _ in CATEGORIES}
    if len(rows) != 1634 or len(np.unique(rows)) != len(rows) or counts != reference["category_counts"]:
        raise ValueError("The exact original GFRP cohort changed")
    torch.set_num_threads(4)
    data = numeric_only_training_view(ResearchData(args.data_dir))
    test_rows, _, _ = attach_complete_test(data, args.frozen_data_dir, args.split_path)
    if not np.isin(rows, test_rows).all() or (data.observed[rows].sum(1) < 28).any():
        raise ValueError("The locked cohort is not the original eligible external panel")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint, _ = load_dependency_model(args.checkpoint, data, args.policy_manifest, device)
    if checkpoint["stage"] != "mvc" or checkpoint["completed_epoch"] != reference["gfrp_checkpoint_epoch"]:
        raise ValueError("Expected the original GFRP checkpoint")
    args.output_dir.mkdir(parents=True)
    args.figure_dir.mkdir(parents=True)
    started = time.monotonic()
    manifest = {"status": "running", "version": "gfrp_umap_grid_v1", "created_utc": datetime.now(timezone.utc).isoformat(),
                **hashes, "reference_manifest_sha256": digest(reference_path),
                "reference_coordinates_sha256": digest(points_path), "code_sha256": digest(Path(__file__)),
                "profiles": len(rows), "dimensions": 192, "category_counts": counts,
                "profile_rows_sha256": array_hash(rows), "forward_pass": 1,
                "input": "all observed numerical values with no target query tokens",
                "normalization": "L2 normalize frozen first-pass FOOD embeddings",
                "n_neighbors": list(NEIGHBORS), "min_dist": list(MIN_DISTANCES), "fixed_umap": FIXED,
                "umap_version": importlib.metadata.version("umap-learn"),
                "training_performed": False, "labels_provided_to_umap": False,
                "paper_modified": False, "scope": "exploratory visualization comparison, not model selection"}
    write_json(args.output_dir / "manifest.json", manifest)
    try:
        values = extract_food_embeddings(model, data, rows, device, forward_pass=1)
        normalized = (values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)).astype(np.float32)
        np.save(args.output_dir / "gfrp_first_food_192d.npy", values)
        manifest["embeddings_sha256"] = digest(args.output_dir / "gfrp_first_food_192d.npy")
        manifest["normalized_array_sha256"] = array_hash(normalized)
        cohort[["profile_index", "category"]].to_csv(args.output_dir / "cohort.csv", index=False)
        del model, data
        coordinates, records, per_category = {}, [], []
        with threadpool_limits(limits=4):
            high_distances = pairwise_distances(normalized, metric="cosine")
            np.fill_diagonal(high_distances, 0)
            high_ovr = ovr_silhouettes(high_distances, labels)
            expected = pd.read_csv(args.reference_dir / "silhouette_summary.csv").set_index("method").loc[
                METHOD, "mean_one_vs_rest_cosine_silhouette"]
            if not np.isclose(high_ovr.mean(), expected, atol=2e-6, rtol=0):
                raise ValueError("Re-extracted FOOD embeddings do not reproduce the original silhouette")
            manifest["original_192d_mean_ovr_cosine_silhouette"] = float(high_ovr.mean())
            high_purity, _ = neighbor_purity(normalized, labels)
            manifest["original_192d_macro_neighbor_purity_15"] = high_purity
            print(f"Frozen {len(rows)} profiles, original 192D silhouette {high_ovr.mean():.8f}", flush=True)
            for neighbors in NEIGHBORS:
                for distance in MIN_DISTANCES:
                    tick = time.monotonic()
                    layout = umap.UMAP(n_neighbors=neighbors, min_dist=distance, **FIXED)
                    xy = layout.fit_transform(normalized).astype(np.float32)
                    coordinates[neighbors, distance] = xy
                    distances = pairwise_distances(xy, metric="euclidean")
                    np.fill_diagonal(distances, 0)
                    ovr = ovr_silhouettes(distances, labels)
                    purity, category_purity = neighbor_purity(xy, labels)
                    trust = trustworthiness(normalized, xy, n_neighbors=15, metric="euclidean")
                    record = {"n_neighbors": neighbors, "min_dist": distance,
                              "mean_ovr_silhouette_2d": float(ovr.mean()),
                              "macro_neighbor_purity_15_2d": purity,
                              "trustworthiness_15": float(trust), "elapsed_seconds": time.monotonic() - tick,
                              "is_current": neighbors == 30 and distance == 0.05}
                    records.append(record)
                    per_category.extend({"n_neighbors": neighbors, "min_dist": distance, "category": category,
                                         "profiles": counts[category], "ovr_silhouette_2d": float(ovr[i]),
                                         "neighbor_purity_15_2d": float(category_purity[i])}
                                        for i, (category, _) in enumerate(CATEGORIES))
                    pd.DataFrame(records).to_csv(args.output_dir / "metrics.csv", index=False)
                    print(f"n_neighbors={neighbors}, min_dist={distance:g}: OVR={ovr.mean():.4f}, "
                          f"purity={purity:.4f}, trust={trust:.4f}", flush=True)
        # Baseline layout is recomputed with the same cohort and library, not copied into the grid.
        manifest["reference_coordinate_max_absolute_difference"] = float(np.max(np.abs(
            coordinates[30, 0.05] - cohort[["umap_1", "umap_2"]].to_numpy())))
        pd.concat([pd.DataFrame({"n_neighbors": n, "min_dist": d, "profile_index": rows,
                                 "category": labels, "umap_1": xy[:, 0], "umap_2": xy[:, 1]})
                   for (n, d), xy in coordinates.items()]).to_csv(args.output_dir / "coordinates.csv.gz", index=False)
        pd.DataFrame(per_category).to_csv(args.output_dir / "per_category_metrics.csv", index=False)
        plot_grid(coordinates, records, labels, args.figure_dir)
        for name in ("metrics.csv", "per_category_metrics.csv"):
            (args.figure_dir / name).write_bytes((args.output_dir / name).read_bytes())
        manifest.update(status="complete", settings=len(records), elapsed_seconds=time.monotonic() - started)
        write_json(args.output_dir / "manifest.json", manifest)
        write_json(args.figure_dir / "manifest.json", manifest)
    except Exception as error:
        manifest.update(status="failed", error_type=type(error).__name__, error=str(error))
        write_json(args.output_dir / "manifest.json", manifest)
        raise


if __name__ == "__main__":
    main()
