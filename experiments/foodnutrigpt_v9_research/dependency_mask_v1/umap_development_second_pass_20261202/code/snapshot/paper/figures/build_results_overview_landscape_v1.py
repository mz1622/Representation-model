"""Build the landscape study figure and the appendix UMAP comparison."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


BLUE = "#17365D"
PURPLE = "#844A8F"
GREEN = "#33875B"
ORANGE = "#E17C26"
GRAY = "#777777"
METHODS = [
    ("FoodFormer", BLUE, "o"),
    ("Random forest", GREEN, "^"),
    ("XGBoost", ORANGE, "s"),
    ("K nearest neighbours", GRAY, "P"),
    ("Denoising autoencoder", "#A76538", "v"),
]
CATEGORIES = [
    ("Grains & starchy staples", "#4477AA"),
    ("Vegetables, legumes & nuts", "#228833"),
    ("Fruit & juices", "#CCBB44"),
    ("Meat, fish & eggs", "#EE6677"),
    ("Dairy & milk", "#66CCEE"),
    ("Sugars & fats", "#AA3377"),
]
REPRESENTATIONS = [
    ("FoodFormer-GFRP", "V5+GFRP · first forward", PURPLE),
    ("FoodFormer", "FoodFormer · second forward", BLUE),
    ("PCA", "PCA-192", GREEN),
    ("Random", "Random-192", GRAY),
]


def style_axis(ax):
    ax.tick_params(labelsize=8)
    ax.grid(axis="x", color="#e4e9ed", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def panel_title(fig, letter, heading, x, y):
    fig.text(x, y, letter, fontsize=15, weight="bold", va="top")
    fig.text(x + 0.029, y - 0.002, heading, fontsize=11,
             weight="semibold", va="top")


def draw_umap(ax, coordinates, method, cohort):
    selected = coordinates[coordinates.method.eq(method)]
    if len(selected) != cohort or selected.profile_index.nunique() != cohort:
        raise ValueError(f"Different UMAP cohort for {method}")
    rng = np.random.default_rng(20261115)
    for category, color in CATEGORIES:
        points = selected.loc[selected.category.eq(category), ["umap_1", "umap_2"]].to_numpy()
        points = points[rng.permutation(len(points))]
        ax.scatter(points[:, 0], points[:, 1], s=3.0, alpha=0.75,
                   color=color, linewidths=0, rasterized=True)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("UMAP 1", fontsize=8)
    ax.set_ylabel("UMAP 2", fontsize=8)
    ax.spines[:].set_visible(False)


def category_legend(fig, location, columns):
    handles = [Line2D([], [], marker="o", linestyle="", color=color,
                      markersize=4, label=category)
               for category, color in CATEGORIES]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=location,
               ncol=columns, frameon=False, fontsize=8, columnspacing=1.1,
               handletextpad=0.3)


def save_figure(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    fig.savefig(path.with_suffix(".png"), dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "architecture-image", "output", "appendix-output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--results-json", type=Path,
                        help="Frozen report snapshot, including the prediction readout and sampling seed")
    parser.add_argument("--representation-dir", type=Path,
                        help="Versioned coordinates, original-space scores, and shared UMAP manifest")
    args = parser.parse_args()
    result_path = args.results_json or args.run / "paper_results.json"
    results = json.loads(result_path.read_text(encoding="utf-8"))
    benchmark = pd.DataFrame(results["benchmark"])
    external = benchmark[benchmark.partition.eq("complete_test")].set_index("method")
    subset = pd.DataFrame(results["minimum_cover"])
    subset = subset[subset.partition.eq("complete_test")].set_index("method")
    taiwan = pd.DataFrame(results["taiwan"])
    primary_seed = results.get("single_taiwan_sampling_seed", 20261027)
    if not taiwan.loc[taiwan.shots.gt(0), "seed"].eq(primary_seed).all():
        raise ValueError("The figure must use one common Taiwan sampling seed")
    zero = taiwan[taiwan.shots.eq(0)].set_index("method")
    few = taiwan[taiwan.shots.gt(0)].set_index(["method", "shots"])
    representation_root = args.representation_dir or args.run / "embeddings_foodformer_gfrp"
    silhouette = pd.read_csv(representation_root / "silhouette_summary.csv").set_index("method")
    coordinates = pd.read_csv(representation_root / "umap_coordinates.csv.gz")
    metadata = json.loads((representation_root / "manifest.json").read_text(encoding="utf-8"))
    if metadata.get("status") != "complete" or metadata["data_sha256"] != results["data_manifest_sha256"]:
        raise ValueError("The representation analysis is incomplete or used a different benchmark")
    cohort = sum(metadata["category_counts"].values())
    reference_cohort = coordinates.loc[coordinates.method.eq(REPRESENTATIONS[0][1]),
                                       ["profile_index", "category"]].reset_index(drop=True)
    for _, method, _ in REPRESENTATIONS:
        current_cohort = coordinates.loc[coordinates.method.eq(method),
                                        ["profile_index", "category"]].reset_index(drop=True)
        if len(current_cohort) != cohort or not current_cohort.equals(reference_cohort):
            raise ValueError(f"The UMAP profiles, labels, or ordering differ for {method}")
    if "sparse" in results:
        sparse = pd.DataFrame(results["sparse"])
        sparse["visible_budget"] = sparse.visible_budget.astype(str)
    else:
        sparse = pd.read_csv(args.run / "sparse_full_external/summary.csv",
                             dtype={"visible_budget": str})
    sparse = sparse.set_index(["method", "visible_budget"])
    for name in external.index:
        if name in sparse.index.get_level_values("method"):
            if not np.isclose(sparse.loc[(name, "all"), "macro_scaled_log_mae_mean"],
                              external.loc[name, "macro_scaled_log_mae"], atol=1e-7, rtol=0):
                raise ValueError(f"{name}: the All input condition differs from Validation 1")

    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(13.8, 8.2), facecolor="white")
    panel_title(fig, "A", "FoodFormer architecture", 0.018, 0.978)
    ax = fig.add_axes([0.021, 0.552, 0.450, 0.392])
    ax.imshow(plt.imread(args.architecture_image))
    ax.axis("off")

    panel_title(fig, "B", "FoodFormer-GFRP UMAP", 0.485, 0.978)
    ax = fig.add_axes([0.492, 0.575, 0.224, 0.351])
    draw_umap(ax, coordinates, REPRESENTATIONS[0][1], cohort)

    panel_title(fig, "C", "Silhouette on categories", 0.747, 0.978)
    ax = fig.add_axes([0.821, 0.590, 0.159, 0.322])
    scores = [float(silhouette.loc[key, "mean_one_vs_rest_cosine_silhouette"])
              for _, key, _ in REPRESENTATIONS]
    y = np.arange(len(REPRESENTATIONS))
    ax.barh(y, scores, color=[color for _, _, color in REPRESENTATIONS], height=0.62)
    ax.set_yticks(y, [name for name, _, _ in REPRESENTATIONS], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(0, max(scores) * 1.25)
    ax.set_xlabel("Mean cosine silhouette", fontsize=8)
    style_axis(ax)
    ax.spines["left"].set_visible(False)
    for index, score in enumerate(scores):
        ax.text(score + 0.002, index, f"{score:.3f}", va="center", fontsize=7.5)
    category_legend(fig, (0.51, 0.518), 6)

    panel_title(fig, "D", "Validation results", 0.018, 0.467)
    ax = fig.add_axes([0.125, 0.085, 0.273, 0.332])
    labels = ["FoodFormer", "XGBoost", "RF", "DAE", "KNN",
              "XGBoost (4 sources)", "RF (4 sources)"]
    order = ["FoodFormer", "XGBoost", "Random forest",
             "Denoising autoencoder", "K nearest neighbours"]
    validation1 = [float(external.loc[name, "macro_scaled_log_mae"]) for name in order]
    validation1.extend(float(subset.loc[name, "macro_scaled_log_mae"]) for name in ("xgb", "rf"))
    validation2_order = [*order, "XGBoost (4 sources)", "Random forest (4 sources)"]
    missing = set(validation2_order) - set(zero.index)
    if missing or zero.index.duplicated().any():
        raise ValueError(f"Validation 2 requires one zero-shot result per model. Missing: {sorted(missing)}")
    validation2 = [float(zero.loc[name, "macro_scaled_log_mae"]) for name in validation2_order]
    if not np.isfinite(validation1 + validation2).all():
        raise ValueError("Validation results contain missing or nonfinite metrics")
    y = np.arange(len(labels))
    ax.barh(y - 0.17, validation1, height=0.30, color=BLUE, label="Validation 1")
    ax.barh(y + 0.17, validation2, height=0.30, color="#69A99A", label="Validation 2")
    for index, (first, second) in enumerate(zip(validation1, validation2, strict=True)):
        ax.text(first + 0.004, index - 0.17, f"{first:.3f}", va="center", fontsize=7)
        ax.text(second + 0.004, index + 0.17, f"{second:.3f}", va="center", fontsize=7)
    ax.set_yticks(y, labels, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(0, max(validation1 + validation2) * 1.22)
    ax.set_xlabel("MAE", fontsize=8)
    style_axis(ax)
    ax.spines["left"].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
              frameon=False, fontsize=7.5, columnspacing=0.8)

    panel_title(fig, "E", "Fewer observations", 0.444, 0.467)
    ax = fig.add_axes([0.477, 0.085, 0.220, 0.332])
    budgets = ["5", "10", "20", "40", "all"]
    for name, color, marker in METHODS:
        values = [float(sparse.loc[(name, budget), "macro_scaled_log_mae_mean"]) for budget in budgets]
        ax.plot(range(len(budgets)), values, color=color, marker=marker,
                linewidth=1.3, markersize=3.5)
    ax.set_xticks(range(len(budgets)), ["5", "10", "20", "40", "All"])
    ax.set_xlabel("Unmasked values number", fontsize=8)
    ax.set_ylabel("MAE", fontsize=8)
    style_axis(ax)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", color="#e4e9ed", linewidth=0.6)

    panel_title(fig, "F", "Few shots on Taiwan data", 0.735, 0.467)
    ax = fig.add_axes([0.772, 0.085, 0.211, 0.332])
    for name, color, marker in METHODS:
        if name == "Denoising autoencoder":
            continue
        values = [float(few.loc[(name, shots), "macro_scaled_log_mae"]) for shots in (8, 32, 128)]
        ax.plot(range(3), values, color=color, marker=marker, linewidth=1.3, markersize=3.5)
    ax.set_xticks(range(3), ["8", "32", "128"])
    ax.set_xlabel("Number of shots", fontsize=8)
    ax.set_ylabel("MAE", fontsize=8)
    style_axis(ax)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", color="#e4e9ed", linewidth=0.6)
    handles = [Line2D([], [], color=color, marker=marker, linewidth=1,
                      label={"Random forest": "RF", "K nearest neighbours": "KNN",
                             "Denoising autoencoder": "DAE (E)"}.get(name, name))
               for name, color, marker in METHODS]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.51, 0.022),
                ncol=5, frameon=False, fontsize=8, columnspacing=1.4)
    save_figure(fig, args.output)

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.8), facecolor="white")
    for index, (ax, (name, method, _)) in enumerate(zip(axes, REPRESENTATIONS[1:], strict=True)):
        draw_umap(ax, coordinates, method, cohort)
        ax.set_anchor("S")
        fig.text(0.04 + index * 0.327, 0.94, f"{chr(65 + index)}   {name}",
                 fontsize=11, weight="semibold", va="top")
    category_legend(fig, (0.51, 0.080), 3)
    fig.subplots_adjust(left=0.04, right=0.98, bottom=0.22, top=0.91, wspace=0.25)
    save_figure(fig, args.appendix_output)
    print(args.output)
    print(args.appendix_output)


if __name__ == "__main__":
    main()
