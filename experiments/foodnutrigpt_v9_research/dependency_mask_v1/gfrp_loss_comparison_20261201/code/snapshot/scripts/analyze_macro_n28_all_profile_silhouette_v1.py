#!/usr/bin/env python3
"""Exact cosine-silhouette audit on all profiles in the prior n>=28 UMAP.

The standard sklearn silhouette implementation materializes an O(N^2)
distance matrix.  This script computes the exact same result in blocks and
therefore evaluates all 15,685 profiles without subsampling.  One-vs-rest uses
the standard binary definition: one macro category versus every other profile.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from foodcomp.research_no_foodname_v1 import numeric_only_training_view  # noqa: E402
from foodcomp.research_r0 import ResearchData  # noqa: E402
from analyze_gepc_global_macro_umap_v1 import (  # noqa: E402
    CATEGORY_ORDER,
    OTHER,
    macro_labels,
)
from analyze_macro_n28_representation_silhouette_v1 import (  # noqa: E402
    MIN_OBSERVED_AXES,
    PCA_DIMENSIONS,
    SEED,
    build_pca,
    load_embedding,
)


RANDOM_SEED = SEED + 1_000
METHOD_ORDER = ("V5+CCE", "V5+GEPC", "PCA-192", "Random-192")
COLORS = {
    "V5+CCE": "#17365D",
    "V5+GEPC": "#7A5195",
    "PCA-192": "#F28E2B",
    "Random-192": "#BAB0AC",
}
DISPLAY = {
    "V5+CCE": "V5+CCE\n(first forward)",
    "V5+GEPC": "V5+GEPC\n(first forward)",
    "PCA-192": "PCA-192",
    "Random-192": "Random-192\n(fixed draw)",
}
EXPECTED_COUNTS = {
    "Grains & starchy staples": 3_088,
    "Vegetables, legumes & nuts": 3_887,
    "Fruit & juices": 536,
    "Meat, fish & eggs": 5_643,
    "Dairy & milk": 729,
    "Sugars & fats": 1_802,
}


def l2_normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return (values / np.maximum(norms, 1e-12)).astype(np.float32)


def silhouette_values(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    denominator = np.maximum(a, b)
    result = np.zeros_like(denominator, dtype=np.float64)
    valid = denominator > 0
    result[valid] = (b[valid] - a[valid]) / denominator[valid]
    return result


def exact_all_profile_silhouettes(
    values: np.ndarray,
    labels: np.ndarray,
    *,
    block_size: int,
) -> tuple[float, np.ndarray]:
    """Return exact multiclass and per-class binary cosine silhouettes."""
    values = l2_normalize(values)
    labels = np.asarray(labels, dtype=np.int64)
    n_profiles = len(values)
    n_classes = int(labels.max()) + 1
    counts = np.bincount(labels, minlength=n_classes).astype(np.int64)
    if n_classes < 2 or np.any(counts < 2):
        raise ValueError("every class must contain at least two profiles")
    membership = np.eye(n_classes, dtype=np.float32)[labels]
    multiclass_sum = 0.0
    binary_sums = np.zeros(n_classes, dtype=np.float64)

    for start in range(0, n_profiles, block_size):
        end = min(start + block_size, n_profiles)
        block = values[start:end]
        distances = 1.0 - block @ values.T
        np.maximum(distances, 0.0, out=distances)
        class_sums = distances @ membership
        total_sums = distances.sum(axis=1, dtype=np.float64)
        local_labels = labels[start:end]
        local = np.arange(end - start)
        diagonal = distances[local, np.arange(start, end)].astype(np.float64)

        class_means = class_sums / counts[None, :]
        own_sums = class_sums[local, local_labels].astype(np.float64)
        own_means = (own_sums - diagonal) / (counts[local_labels] - 1)
        other_means = class_means.copy()
        other_means[local, local_labels] = np.inf
        nearest_other = other_means.min(axis=1).astype(np.float64)
        multiclass_sum += silhouette_values(own_means, nearest_other).sum()

        for category in range(n_classes):
            positive = local_labels == category
            category_sums = class_sums[:, category].astype(np.float64)
            positive_count = counts[category]
            negative_count = n_profiles - positive_count
            within = np.empty(end - start, dtype=np.float64)
            between = np.empty(end - start, dtype=np.float64)
            within[positive] = (
                category_sums[positive] - diagonal[positive]
            ) / (positive_count - 1)
            between[positive] = (
                total_sums[positive] - category_sums[positive]
            ) / negative_count
            within[~positive] = (
                total_sums[~positive]
                - category_sums[~positive]
                - diagonal[~positive]
            ) / (negative_count - 1)
            between[~positive] = category_sums[~positive] / positive_count
            binary_sums[category] += silhouette_values(within, between).sum()

    return (
        float(multiclass_sum / n_profiles),
        binary_sums / n_profiles,
    )


def validate_blockwise_implementation() -> None:
    rng = np.random.default_rng(41)
    values = rng.normal(size=(72, 11)).astype(np.float32)
    labels = np.repeat(np.arange(6), 12)
    multiclass, binary = exact_all_profile_silhouettes(
        values, labels, block_size=17
    )
    expected_multi = silhouette_score(values, labels, metric="cosine")
    expected_binary = np.array([
        silhouette_score(values, labels == category, metric="cosine")
        for category in range(6)
    ])
    np.testing.assert_allclose(multiclass, expected_multi, atol=2e-6, rtol=0)
    np.testing.assert_allclose(binary, expected_binary, atol=2e-6, rtol=0)


def plot_metrics(metrics: pd.DataFrame, output: Path) -> None:
    columns = (
        ("six_class_cosine_silhouette", "Six-class cosine silhouette"),
        (
            "mean_one_vs_rest_cosine_silhouette",
            "Mean one-vs-rest cosine silhouette",
        ),
    )
    all_values = metrics[[column for column, _ in columns]].to_numpy()
    lower = min(-0.01, float(all_values.min()) - 0.015)
    upper = max(0.01, float(all_values.max()) + 0.025)
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.8), sharey=True, facecolor="white")
    x = np.arange(len(METHOD_ORDER))
    for axis, (column, title) in zip(axes, columns):
        values = metrics.set_index("method").loc[list(METHOD_ORDER), column].to_numpy()
        bars = axis.bar(
            x,
            values,
            width=0.64,
            color=[COLORS[method] for method in METHOD_ORDER],
            edgecolor="none",
        )
        axis.axhline(0, color="#56616F", linewidth=0.9)
        axis.set_xticks(x, [DISPLAY[method] for method in METHOD_ORDER], fontsize=9)
        axis.set_title(title, fontsize=12, weight="semibold", pad=12)
        axis.set_ylim(lower, upper)
        axis.grid(axis="y", color="#E3E7EB", linewidth=0.7)
        axis.set_axisbelow(True)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.spines["left"].set_color("#B8C0C8")
        axis.spines["bottom"].set_color("#B8C0C8")
        axis.tick_params(axis="x", length=0, pad=8)
        axis.tick_params(axis="y", labelsize=9, colors="#56616F")
        for bar, value in zip(bars, values):
            offset = 0.004 if value >= 0 else -0.004
            label = "≈0.0000" if abs(value) < 0.00005 else f"{value:.4f}"
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                value + offset,
                label,
                ha="center",
                va="bottom" if value >= 0 else "top",
                fontsize=9.5,
                weight="semibold",
                color="#26323D",
            )
    axes[0].set_ylabel("Cosine silhouette", fontsize=10.5)
    fig.suptitle(
        "Representation geometry on the full n=28 UMAP population",
        fontsize=15,
        weight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.925,
        "Six FoodEx2 macro classes  •  all 15,685 filtered development profiles  •  exact blockwise calculation",
        ha="center",
        fontsize=9,
        color="#56616F",
    )
    fig.text(
        0.5,
        0.893,
        "Higher is better; labels are evaluation metadata only",
        ha="center",
        fontsize=8.5,
        color="#687482",
    )
    fig.tight_layout(rect=(0.02, 0.03, 0.995, 0.85), w_pad=2.2)
    for suffix in (".png", ".svg", ".pdf"):
        target = output.with_suffix(suffix)
        fig.savefig(
            target,
            dpi=350 if suffix == ".png" else None,
            bbox_inches="tight",
        )
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--cce-first", type=Path, required=True)
    parser.add_argument("--gepc-first", type=Path, required=True)
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    if args.block_size < 1:
        raise ValueError("--block-size must be positive")
    args.output_dir.mkdir(parents=True)
    figures_dir = args.output_dir / "figures"
    figures_dir.mkdir()
    validate_blockwise_implementation()

    data = numeric_only_training_view(ResearchData(args.data_dir, "quarantined"))
    profiles = data.profiles.reset_index(drop=True)
    categories = macro_labels(profiles).gepc_macro_category.astype(str).to_numpy()
    selected = (
        (data.observed.sum(axis=1) >= MIN_OBSERVED_AXES)
        & (categories != OTHER)
    )
    rows = np.flatnonzero(selected)
    category_counts = {
        category: int(np.count_nonzero(categories[rows] == category))
        for category in CATEGORY_ORDER
    }
    if category_counts != EXPECTED_COUNTS:
        raise ValueError(f"population mismatch: {category_counts}")
    encoded = pd.Categorical(
        categories[rows], categories=CATEGORY_ORDER, ordered=True
    ).codes.astype(np.int64)

    print("building train-only PCA-192", flush=True)
    pca_values, pca = build_pca(data)
    representations = {
        "V5+CCE": np.asarray(load_embedding(args.cce_first, len(profiles))[rows]),
        "V5+GEPC": np.asarray(load_embedding(args.gepc_first, len(profiles))[rows]),
        "PCA-192": pca_values[rows],
        "Random-192": np.random.default_rng(RANDOM_SEED).normal(
            size=(len(rows), PCA_DIMENSIONS)
        ).astype(np.float32),
    }

    metric_rows = []
    ovr_rows = []
    for method in METHOD_ORDER:
        print(f"exact all-profile silhouettes: {method}", flush=True)
        multiclass, binary = exact_all_profile_silhouettes(
            representations[method], encoded, block_size=args.block_size
        )
        for category, value in zip(CATEGORY_ORDER, binary):
            ovr_rows.append({
                "method": method,
                "category": category,
                "one_vs_rest_cosine_silhouette": float(value),
            })
        metric_rows.append({
            "method": method,
            "selected_forward": (
                "first" if method in ("V5+CCE", "V5+GEPC")
                else "fixed draw" if method == "Random-192" else ""
            ),
            "dimensions": PCA_DIMENSIONS,
            "profiles": len(rows),
            "six_class_cosine_silhouette": multiclass,
            "mean_one_vs_rest_cosine_silhouette": float(binary.mean()),
        })
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(args.output_dir / "metrics.csv", index=False)
    pd.DataFrame(ovr_rows).to_csv(
        args.output_dir / "one_vs_rest_by_category.csv", index=False
    )
    pd.DataFrame({
        "category": list(CATEGORY_ORDER),
        "profiles": [category_counts[category] for category in CATEGORY_ORDER],
    }).to_csv(args.output_dir / "category_counts.csv", index=False)
    plot_metrics(metrics, figures_dir / "all_profile_silhouette_comparison")

    manifest = {
        "status": "complete",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "population": "all development profiles matching the prior GEPC n=28 UMAP",
        "profiles": int(len(rows)),
        "minimum_observed_axes": MIN_OBSERVED_AXES,
        "categories": list(CATEGORY_ORDER),
        "profiles_per_category": category_counts,
        "methods": list(METHOD_ORDER),
        "selected_forwards": {"V5+CCE": "first", "V5+GEPC": "first"},
        "metric_definition": {
            "six_class": "standard per-profile cosine silhouette over six labels, averaged over all 15,685 profiles",
            "one_vs_rest": "for each category, standard binary cosine silhouette using that category versus every remaining profile; final value is the equal mean over six category scores",
            "subsampling": False,
            "calculation": "exact blockwise pairwise cosine distances",
            "block_size": args.block_size,
        },
        "scope_warning": "This includes training profiles and is a descriptive representation-geometry audit, not held-out predictive performance.",
        "pca": {
            "dimensions": PCA_DIMENSIONS,
            "fit_partition": "training only",
            "explained_variance_ratio_sum": float(pca.explained_variance_ratio_.sum()),
        },
        "random": {
            "dimensions": PCA_DIMENSIONS,
            "seed": RANDOM_SEED,
            "policy": "one fixed predeclared Gaussian draw; no visual or metric selection",
        },
        "label_use": "evaluation only; labels are not representation inputs",
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(metrics.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
