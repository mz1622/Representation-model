"""Render the published analysis figures without data, weights, or embeddings."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.release_dir
    meta = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    points = pd.read_csv(root / "umap_coordinates.csv.gz")
    scores = pd.read_csv(root / "layout_metrics.csv").set_index("setting")
    renderer = root / "code/snapshot/paper/figures/build_results_overview_landscape_v1.py"
    spec = importlib.util.spec_from_file_location("paper_style", renderer)
    paper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(paper)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})

    def draw(ax, key, title):
        part = points[points.setting.eq(key)].sort_values("point_id")
        if len(part) != meta["profiles"]:
            raise ValueError("Incomplete coordinate panel: " + key)
        part = part.astype({"umap_1": "float32", "umap_2": "float32"})
        part = part.rename(columns={"point_id": "profile_index"}).assign(method="current")
        paper.draw_umap(ax, part, "current", meta["profiles"])
        ax.set_title(title, fontsize=11, weight="semibold", pad=10)

    def save(fig, stem, dpi=260):
        for extension in ("png", "pdf", "svg"):
            path = args.output_dir / (stem+"."+extension)
            fig.savefig(path, dpi=dpi, bbox_inches="tight")
            if extension == "svg":
                path.write_text("\n".join(line.rstrip() for line in path.read_text(encoding="utf-8").splitlines())+"\n", encoding="utf-8")
        plt.close(fig)

    def comparison(name, entries, subtitle):
        fig, axes = plt.subplots(1, len(entries), figsize=(4.1*len(entries), 4.7), facecolor="white", squeeze=False)
        for ax, (key, label) in zip(axes.flat, entries):
            draw(ax, key, label)
        fig.suptitle(subtitle, fontsize=12, y=.99)
        paper.category_legend(fig, (.51, .065), 3)
        fig.subplots_adjust(left=.035, right=.985, bottom=.23, top=.88, wspace=.18)
        save(fig, name)

    comparison("matched_baseline_controls", [("food_baseline", "FoodFormer second pass"),
        ("pca_baseline", "PCA"), ("random_baseline", "Random")],
        "Same 14,451 profiles | neighbours = 10, minimum distance = 0.02")
    for key, title in [("pca_baseline", "PCA"), ("random_baseline", "Random")]:
        fig, ax = plt.subplots(figsize=(7.2, 5.6), facecolor="white")
        draw(ax, key, title)
        paper.category_legend(fig, (.51, .07), 3)
        fig.subplots_adjust(left=.075, right=.98, bottom=.23, top=.90)
        save(fig, key)
    winner = meta["chosen_setting"]["setting"]
    params = meta["chosen_umap"]
    pca_key = "pca_selected" if "pca_selected" in scores.index else "pca_baseline"
    random_key = "random_selected" if "random_selected" in scores.index else "random_baseline"
    comparison("matched_selected_controls", [(winner, "FoodFormer second pass"), (pca_key, "PCA"), (random_key, "Random")],
        f"Same profiles | neighbours = {params['n_neighbors']}, minimum distance = {params['min_dist']:g}, repulsion = {params['repulsion_strength']:g}")
    comparison("food_baseline_vs_selected", [("food_baseline", "Paper parameters"), (winner, "Selected exploratory layout")],
        "Second-pass FOOD | unchanged 192D representations and profiles")
    fig, axes = plt.subplots(4, 3, figsize=(14.4, 16), facecolor="white")
    for ri, n in enumerate(meta["grid"]["n_neighbors"]):
        for ci, distance in enumerate(meta["grid"]["min_dist"]):
            key = "food_baseline" if (n, distance) == (10, .02) else f"food_n{n}_d{distance:g}"
            draw(axes[ri, ci], key, f"neighbours {n}, min distance {distance:g}\n2D OVR {scores.loc[key, 'mean_ovr_silhouette_2d']:.4f}")
    paper.category_legend(fig, (.51, .025), 3)
    fig.subplots_adjust(left=.045, right=.985, top=.965, bottom=.075, hspace=.30, wspace=.18)
    save(fig, "food_neighbour_distance_grid", dpi=200)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.7), facecolor="white")
    for ax, (strength, negative) in zip(axes.flat, meta["second_stage_repulsion_and_negative_sample_rate"]):
        key = f"food_repulsion{strength:g}_negative{negative}"
        r = scores.loc[key]
        draw(ax, key, f"repulsion {r['repulsion_strength']:g}, negatives {int(r['negative_sample_rate'])}\n2D OVR {r['mean_ovr_silhouette_2d']:.4f}")
    paper.category_legend(fig, (.51, .035), 3)
    fig.subplots_adjust(left=.055, right=.985, top=.95, bottom=.13, hspace=.27, wspace=.18)
    save(fig, "food_repulsion_grid", dpi=220)
    fig, ax = plt.subplots(figsize=(7.8, 6.2), facecolor="white")
    draw(ax, winner, "FoodFormer second-pass FOOD representation")
    paper.category_legend(fig, (.51, .07), 3)
    fig.subplots_adjust(left=.075, right=.98, bottom=.23, top=.90)
    save(fig, "food_selected")
    print("Rendered eight figure sets from published 2D coordinates")


if __name__ == "__main__":
    main()
