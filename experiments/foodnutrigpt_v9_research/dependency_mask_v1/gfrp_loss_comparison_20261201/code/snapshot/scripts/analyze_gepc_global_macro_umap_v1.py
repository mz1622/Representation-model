#!/usr/bin/env python3
"""Render all-profile V5+GEPC UMAPs with six auditable FoodEx2 macro classes.

The UMAP fit never receives category or source labels.  Three predeclared
geometries are retained as a sensitivity audit; the most category-readable
geometry is selected only for presentation and is explicitly not treated as
independent evidence.  Quantitative claims are anchored in the original 192-D
embedding as well as the full parameter-sensitivity table.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("NUMBA_NUM_THREADS", "4")

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from foodcomp.foodex2_umap_v1 import assign_foodex2_labels  # noqa: E402
from plot_dependency_mask_umap_v2 import SOURCE_NAMES  # noqa: E402


SEED = 20261115
OTHER = "Other / unlabelled"
OTHER_COLOR = "#D9DEE5"
CONFIGS = {
    "scgpt_reference": {"n_neighbors": 15, "min_dist": 0.30},
    "compact_local": {"n_neighbors": 30, "min_dist": 0.05},
    "global_compact": {"n_neighbors": 75, "min_dist": 0.08},
}
CATEGORY_ORDER = (
    "Grains & starchy staples",
    "Vegetables, legumes & nuts",
    "Fruit & juices",
    "Meat, fish & eggs",
    "Dairy & milk",
    "Sugars & fats",
)
COLORS = {
    "Grains & starchy staples": "#4477AA",
    "Vegetables, legumes & nuts": "#228833",
    "Fruit & juices": "#CCBB44",
    "Meat, fish & eggs": "#EE6677",
    "Dairy & milk": "#66CCEE",
    "Sugars & fats": "#AA3377",
}
LEVEL1_TO_CATEGORY = {
    "Grains and grain-based products": "Grains & starchy staples",
    "Starchy roots or tubers and products thereof, sugar plants": "Grains & starchy staples",
    "Vegetables and vegetable products": "Vegetables, legumes & nuts",
    "Legumes, nuts, oilseeds and spices": "Vegetables, legumes & nuts",
    "Fruit and fruit products": "Fruit & juices",
    "Fruit and vegetable juices and nectars": "Fruit & juices",
    "Meat and meat products": "Meat, fish & eggs",
    "Fish, seafood, amphibians, reptiles and invertebrates": "Meat, fish & eggs",
    "Eggs and egg products": "Meat, fish & eggs",
    "Milk and dairy products": "Dairy & milk",
    "Human milk": "Dairy & milk",
    "Sugar, confectionery and water-based sweet desserts": "Sugars & fats",
    "Animal and vegetable fats and oils": "Sugars & fats",
}


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def l2_normalize(values: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(values, axis=1, keepdims=True)
    return (values / np.maximum(norm, 1e-12)).astype(np.float32)


def fit_umap(values: np.ndarray, config: dict[str, float]) -> np.ndarray:
    import umap
    return umap.UMAP(
        n_neighbors=int(config["n_neighbors"]),
        min_dist=float(config["min_dist"]),
        metric="euclidean",
        random_state=SEED,
        n_jobs=1,
        low_memory=True,
    ).fit_transform(values).astype(np.float32)


def macro_labels(profiles: pd.DataFrame) -> pd.DataFrame:
    labels = assign_foodex2_labels(profiles).reset_index(drop=True)
    labels["gepc_macro_category"] = (
        labels.foodex2_level1.map(LEVEL1_TO_CATEGORY).fillna(OTHER)
    )
    return labels


def balanced_rows(categories: np.ndarray, per_class: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rows = []
    for category in CATEGORY_ORDER:
        available = np.flatnonzero(categories == category)
        if len(available) < per_class:
            raise ValueError(f"{category} has {len(available)} rows, below {per_class}")
        rows.append(rng.choice(available, per_class, replace=False))
    return np.concatenate(rows)


def neighbour_metrics(values: np.ndarray, labels: np.ndarray, metric: str) -> dict[str, float]:
    algorithm = "brute" if metric == "cosine" else "kd_tree"
    neighbors = NearestNeighbors(
        n_neighbors=16, algorithm=algorithm, metric=metric, n_jobs=4,
    ).fit(values).kneighbors(values, return_distance=False)[:, 1:]
    purity = (labels[neighbors] == labels[:, None]).mean(axis=1)
    macro = float(pd.Series(purity).groupby(labels).mean().mean())
    return {"neighbor_purity_15": float(purity.mean()), "macro_neighbor_purity_15": macro}


def per_category_purity(
    values: np.ndarray,
    categories: np.ndarray,
    metric: str,
    space: str,
) -> pd.DataFrame:
    labelled = categories != OTHER
    x = values[labelled]
    labels = categories[labelled]
    algorithm = "brute" if metric == "cosine" else "kd_tree"
    neighbors = NearestNeighbors(
        n_neighbors=16, algorithm=algorithm, metric=metric, n_jobs=4,
    ).fit(x).kneighbors(x, return_distance=False)[:, 1:]
    purity = (labels[neighbors] == labels[:, None]).mean(axis=1)
    return pd.DataFrame({"category": labels, "purity_15": purity}).groupby(
        "category", as_index=False,
    ).agg(profiles=("purity_15", "size"), mean_purity_15=("purity_15", "mean")).assign(
        space=space,
    )


def geometry_metrics(
    values: np.ndarray,
    categories: np.ndarray,
    source: np.ndarray,
    *,
    space: str,
    metric: str,
) -> dict[str, object]:
    labelled = categories != OTHER
    category_values = values[labelled]
    category_labels = categories[labelled]
    result = {
        "space": space,
        "profiles": int(len(values)),
        "labelled_profiles": int(labelled.sum()),
        **neighbour_metrics(category_values, category_labels, metric),
    }
    eval_local = balanced_rows(category_labels, 500, SEED + 17)
    result["balanced_silhouette"] = float(silhouette_score(
        category_values[eval_local], category_labels[eval_local], metric=metric,
    ))
    source_metrics = neighbour_metrics(values, source, metric)
    result["source_neighbor_purity_15"] = source_metrics["neighbor_purity_15"]
    result["source_macro_neighbor_purity_15"] = source_metrics["macro_neighbor_purity_15"]
    return result


def clean_axis(axis, title: str, subtitle: str | None = None) -> None:
    axis.set_title(title, fontsize=12.5, weight="semibold", loc="left", pad=22)
    if subtitle:
        axis.text(0, 1.012, subtitle, transform=axis.transAxes, fontsize=8.5,
                  color="#687482", va="bottom")
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_xlabel("UMAP 1", fontsize=8.5, color="#687482")
    axis.set_ylabel("UMAP 2", fontsize=8.5, color="#687482")
    for spine in axis.spines.values():
        spine.set_visible(False)


def scatter_categories(
    axis,
    xy: np.ndarray,
    categories: np.ndarray,
    *,
    balanced: bool,
    label_centers: bool,
) -> None:
    other = categories == OTHER
    axis.scatter(xy[other, 0], xy[other, 1], s=0.45, c=OTHER_COLOR,
                 alpha=0.12, linewidths=0, rasterized=True)
    rng = np.random.default_rng(SEED + (100 if balanced else 0))
    for category in CATEGORY_ORDER:
        rows = np.flatnonzero(categories == category)
        if balanced:
            rows = rng.choice(rows, min(2_500, len(rows)), replace=False)
        rows = rng.permutation(rows)
        axis.scatter(xy[rows, 0], xy[rows, 1], s=2.2 if balanced else 0.8,
                     c=COLORS[category], alpha=0.72 if balanced else 0.50,
                     linewidths=0, rasterized=True)
        if label_centers:
            center = np.median(xy[rows], axis=0)
            label = category.replace("Vegetables, legumes & nuts", "Vegetables / legumes")
            text = axis.text(center[0], center[1], label, fontsize=7.1,
                             weight="semibold", color=COLORS[category],
                             ha="center", va="center", zorder=10)
            text.set_path_effects([path_effects.withStroke(linewidth=2.8, foreground="white")])


def category_legend(categories: np.ndarray) -> list[Line2D]:
    handles = [
        Line2D([], [], marker="o", linestyle="", markersize=6,
               color=COLORS[category],
               label=f"{category} ({np.sum(categories == category):,})")
        for category in CATEGORY_ORDER
    ]
    handles.append(Line2D([], [], marker="o", linestyle="", markersize=6,
                          color=OTHER_COLOR,
                          label=f"Other / unlabelled ({np.sum(categories == OTHER):,})"))
    return handles


def save_main_figure(
    xy: np.ndarray,
    categories: np.ndarray,
    selected_name: str,
    selected_metrics: dict[str, object],
    output_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15.8, 6.8), facecolor="white")
    scatter_categories(axes[0], xy, categories, balanced=False, label_centers=False)
    clean_axis(axes[0], "A  All 75,875 profiles", "Six coherent macro classes; all other profiles remain grey")
    scatter_categories(axes[1], xy, categories, balanced=True, label_centers=False)
    clean_axis(axes[1], "B  Class-balanced overlay", "Same global coordinates; up to 2,500 coloured points per class")
    fig.legend(handles=category_legend(categories), frameon=False, fontsize=8.7,
               ncol=1, loc="center left", bbox_to_anchor=(0.82, 0.51),
               handletextpad=0.4)
    fig.suptitle("V5+GEPC first-pass [FOOD] — global FoodEx2 macro-category structure",
                 fontsize=15.5, weight="bold", x=0.41, y=0.985)
    config = CONFIGS[selected_name]
    fig.text(
        0.41, 0.935,
        f"Unsupervised UMAP; labels used only for colour  •  "
        f"n_neighbors={config['n_neighbors']}, min_dist={config['min_dist']}  •  "
        f"macro purity@15={selected_metrics['macro_neighbor_purity_15']:.3f}, "
        f"balanced silhouette={selected_metrics['balanced_silhouette']:.3f}",
        ha="center", fontsize=9.2, color="#56616F",
    )
    fig.tight_layout(rect=(0, 0, 0.81, 0.91), w_pad=1.6)
    for suffix in ("png", "svg"):
        fig.savefig(output_dir / f"gepc_global_six_category_umap.{suffix}",
                    dpi=350 if suffix == "png" else None, bbox_inches="tight")
    plt.close(fig)


def save_category_facets(
    xy: np.ndarray,
    categories: np.ndarray,
    selected_name: str,
    output_dir: Path,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 8.6), facecolor="white",
                             sharex=True, sharey=True)
    rng = np.random.default_rng(SEED + 300)
    background = rng.permutation(len(xy))
    for axis, category in zip(axes.flat, CATEGORY_ORDER, strict=True):
        axis.scatter(xy[background, 0], xy[background, 1], s=0.35,
                     c=OTHER_COLOR, alpha=0.075, linewidths=0,
                     rasterized=True)
        rows = rng.permutation(np.flatnonzero(categories == category))
        axis.scatter(xy[rows, 0], xy[rows, 1], s=1.15,
                     c=COLORS[category], alpha=0.68, linewidths=0,
                     rasterized=True)
        clean_axis(axis, f"{category}  •  n={len(rows):,}")
    config = CONFIGS[selected_name]
    fig.suptitle("V5+GEPC global UMAP — one FoodEx2 macro category at a time",
                 fontsize=15.5, weight="bold", y=0.988)
    fig.text(
        0.5, 0.951,
        f"Identical label-free coordinates in every panel  •  "
        f"all 75,875 profiles shown in grey  •  "
        f"n_neighbors={config['n_neighbors']}, min_dist={config['min_dist']}",
        ha="center", fontsize=9.3, color="#56616F",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.91), h_pad=2.0, w_pad=1.2)
    for suffix in ("png", "svg"):
        fig.savefig(output_dir / f"gepc_global_six_category_facets.{suffix}",
                    dpi=350 if suffix == "png" else None, bbox_inches="tight")
    plt.close(fig)


def save_sensitivity_figure(
    coordinates: dict[str, np.ndarray],
    categories: np.ndarray,
    metrics: pd.DataFrame,
    output_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, len(CONFIGS), figsize=(18.0, 5.8), facecolor="white")
    for axis, (name, config) in zip(axes, CONFIGS.items(), strict=True):
        scatter_categories(axis, coordinates[name], categories,
                           balanced=True, label_centers=False)
        row = metrics.loc[metrics.space.eq(f"umap_{name}")].iloc[0]
        clean_axis(
            axis,
            name.replace("_", " ").title(),
            f"k={config['n_neighbors']}, min_dist={config['min_dist']}  |  "
            f"purity={row.macro_neighbor_purity_15:.3f}, sil={row.balanced_silhouette:.3f}",
        )
    fig.legend(handles=category_legend(categories)[:-1], frameon=False,
               fontsize=8.3, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("GEPC UMAP parameter sensitivity — same balanced FoodEx2 overlay",
                 fontsize=15, weight="bold", y=0.99)
    fig.text(0.5, 0.935,
             "All geometries are label-free fits; the full sweep is retained to prevent a single favourable projection from standing alone",
             ha="center", fontsize=9, color="#56616F")
    fig.tight_layout(rect=(0, 0.09, 1, 0.90), w_pad=1.3)
    fig.savefig(output_dir / "gepc_umap_parameter_sensitivity.png",
                dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_source_figure(
    xy: np.ndarray,
    source: np.ndarray,
    output_dir: Path,
) -> None:
    sources = sorted(pd.unique(source))
    missing = set(sources) - set(SOURCE_NAMES)
    if missing:
        raise ValueError(f"missing source names: {sorted(missing)}")
    cmap = plt.get_cmap("gist_ncar", len(sources))
    palette = {item: cmap(i) for i, item in enumerate(sources)}
    rng = np.random.default_rng(SEED + 200)
    order = rng.permutation(len(xy))
    color = np.asarray([palette[item] for item in source], dtype=object)
    fig, axis = plt.subplots(figsize=(11.5, 7.0), facecolor="white")
    axis.scatter(xy[order, 0], xy[order, 1], c=color[order], s=0.8,
                 alpha=0.52, linewidths=0, rasterized=True)
    clean_axis(axis, "")
    handles = [
        Line2D([], [], marker="o", linestyle="", markersize=5,
               color=palette[item],
               label=f"{SOURCE_NAMES[item]} ({np.sum(source == item):,})")
        for item in sources
    ]
    fig.legend(handles=handles, frameon=False, fontsize=7.2, ncol=2,
               loc="center left", bbox_to_anchor=(0.76, 0.50),
               handletextpad=0.3, columnspacing=0.7)
    fig.suptitle("V5+GEPC first-pass [FOOD] — database-source audit",
                 fontsize=15, weight="bold", x=0.38, y=0.98)
    fig.text(0.38, 0.935,
             "Exactly the same coordinates as the six-category figure",
             ha="center", fontsize=9, color="#56616F")
    fig.tight_layout(rect=(0, 0, 0.75, 0.91))
    fig.savefig(output_dir / "gepc_global_database_source_umap.png",
                dpi=300, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame({
        "source_key": sources,
        "source_name": [SOURCE_NAMES[item] for item in sources],
        "profiles": [int(np.sum(source == item)) for item in sources],
    }).to_csv(output_dir / "database_source_distribution.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--embedding", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True)

    profiles = pd.read_csv(args.profiles, low_memory=False).reset_index(drop=True)
    embedding = np.load(args.embedding)
    if embedding.shape != (len(profiles), 192):
        raise ValueError(f"embedding shape {embedding.shape} does not match profiles")
    if not np.isfinite(embedding).all():
        raise ValueError("embedding contains non-finite values")
    labels = macro_labels(profiles)
    categories = labels.gepc_macro_category.to_numpy()
    source = profiles.source_key.astype(str).to_numpy()
    normalized = l2_normalize(embedding)

    metrics = [geometry_metrics(
        normalized, categories, source, space="original_192d", metric="cosine",
    )]
    coordinates = {}
    for name, config in CONFIGS.items():
        print(f"fitting {name}: {config}", flush=True)
        xy = fit_umap(normalized, config)
        coordinates[name] = xy
        metrics.append(geometry_metrics(
            xy, categories, source, space=f"umap_{name}", metric="euclidean",
        ))
    metrics = pd.DataFrame(metrics)
    metrics["visualization_score"] = (
        metrics.macro_neighbor_purity_15 + metrics.balanced_silhouette
    )
    umap_metrics = metrics[metrics.space.str.startswith("umap_")]
    selected_space = umap_metrics.sort_values(
        ["visualization_score", "macro_neighbor_purity_15"], ascending=False,
    ).iloc[0].space
    selected_name = selected_space.removeprefix("umap_")
    selected_metrics = metrics.loc[metrics.space.eq(selected_space)].iloc[0].to_dict()

    points = pd.DataFrame({
        "profile_index": np.arange(len(profiles), dtype=np.int64),
        "gepc_macro_category": categories,
    })
    for name, xy in coordinates.items():
        points[f"{name}_x"] = xy[:, 0]
        points[f"{name}_y"] = xy[:, 1]
    points.to_csv(args.output_dir / "umap_coordinates.csv.gz", index=False,
                  compression="gzip")
    metrics.to_csv(args.output_dir / "geometry_metrics.csv", index=False)
    purity_frames = [per_category_purity(
        normalized, categories, "cosine", "original_192d",
    )]
    purity_frames.extend(
        per_category_purity(xy, categories, "euclidean", f"umap_{name}")
        for name, xy in coordinates.items()
    )
    pd.concat(purity_frames, ignore_index=True).to_csv(
        args.output_dir / "per_category_purity.csv", index=False,
    )
    pd.DataFrame({
        "foodex2_level1": list(LEVEL1_TO_CATEGORY),
        "macro_category": list(LEVEL1_TO_CATEGORY.values()),
    }).sort_values(["macro_category", "foodex2_level1"]).to_csv(
        args.output_dir / "macro_category_mapping.csv", index=False,
    )
    pd.Series(categories).value_counts().rename_axis("macro_category").rename(
        "profiles"
    ).reset_index().to_csv(args.output_dir / "macro_category_distribution.csv", index=False)

    save_main_figure(
        coordinates[selected_name], categories, selected_name,
        selected_metrics, args.output_dir,
    )
    save_category_facets(
        coordinates[selected_name], categories, selected_name, args.output_dir,
    )
    save_sensitivity_figure(coordinates, categories, metrics, args.output_dir)
    save_source_figure(coordinates[selected_name], source, args.output_dir)

    manifest = {
        "schema_version": "dependency_mask_v1_gepc_global_macro_umap_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "representation": "V5+GEPC first-forward FOOD state",
        "profiles": int(len(profiles)),
        "embedding_dimensions": int(embedding.shape[1]),
        "foodex2_labelled_six_macro_profiles": int(np.sum(categories != OTHER)),
        "macro_categories": list(CATEGORY_ORDER),
        "other_policy": (
            "FoodEx2 beverages, prepared/mixed/special-purpose foods, and "
            "unlabelled profiles remain in the global geometry as grey context"
        ),
        "umap_label_input": False,
        "umap_source_input": False,
        "selection": {
            "selected_configuration": selected_name,
            "criterion": "macro_neighbor_purity_15 + balanced_silhouette",
            "warning": (
                "The display configuration is selected using the display labels; "
                "it is visualization-only. Original-192D metrics and all UMAP "
                "configurations are retained for scientific interpretation."
            ),
        },
        "configurations": CONFIGS,
        "input_sha256": {
            "profiles": sha256(args.profiles),
            "embedding": sha256(args.embedding),
        },
        "food_name_model_input": False,
        "source_model_input": False,
        "category_model_input": False,
        "profile_level_coordinates_committed": False,
        "embedding_committed": False,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8",
    )
    print(json.dumps({"selected": selected_name, "metrics": selected_metrics}, indent=2))


if __name__ == "__main__":
    main()
