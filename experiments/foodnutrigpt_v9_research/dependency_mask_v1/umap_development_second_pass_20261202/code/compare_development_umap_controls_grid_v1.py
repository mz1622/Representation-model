"""Matched PCA/random controls and a bounded second-pass FOOD UMAP study."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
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
import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances, silhouette_score
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits
import umap


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def binary_ovr_scores(values, codes, metric, block_size=512):
    """Exact standard binary silhouettes, with bounded distance-matrix memory."""
    x = np.asarray(values, dtype=np.float64)
    codes = np.asarray(codes, dtype=np.int64)
    n, k = len(x), int(codes.max()) + 1
    counts = np.bincount(codes, minlength=k)
    if len(codes) != n or (counts < 2).any():
        raise ValueError("Invalid silhouette cohort")
    membership = np.eye(k, dtype=np.float64)[codes]
    totals = np.zeros(k, dtype=np.float64)
    for start in range(0, n, block_size):
        end = min(start + block_size, n)
        d = pairwise_distances(x[start:end], x, metric=metric, n_jobs=1)
        d[np.arange(end-start), np.arange(start, end)] = 0
        class_sums = d @ membership
        all_sums = d.sum(axis=1)
        local_codes = codes[start:end]
        for category in range(k):
            positive = local_codes == category
            p, q = counts[category], n-counts[category]
            sums = class_sums[:, category]
            within = np.where(positive, sums/(p-1), (all_sums-sums)/(q-1))
            between = np.where(positive, (all_sums-sums)/q, sums/p)
            denom = np.maximum(within, between)
            s = np.divide(between-within, denom, out=np.zeros_like(denom), where=denom > 0)
            totals[category] += s.sum()
    return totals / n


def validate_metric():
    x = np.random.default_rng(123).normal(size=(72, 7))
    codes = np.tile(np.arange(6), 12)
    for metric in ("cosine", "euclidean"):
        actual = binary_ovr_scores(x, codes, metric, block_size=19)
        expected = np.array([silhouette_score(x, codes == c, metric=metric) for c in range(6)])
        if not np.allclose(actual, expected, atol=1e-10, rtol=0):
            raise ValueError("Blockwise silhouettes differ from sklearn")


def l2(values):
    return (values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)).astype(np.float32)


def purity(xy, codes):
    # X=None excludes self, including when two profiles have identical vectors.
    neighbours = NearestNeighbors(n_neighbors=15, n_jobs=1).fit(xy).kneighbors(return_distance=False)
    individual = (codes[neighbours] == codes[:, None]).mean(axis=1)
    return float(np.mean([individual[codes == c].mean() for c in range(6)]))


def save_figure(fig, directory, stem, dpi=260):
    for ext in ("png", "pdf", "svg"):
        path = directory / f"{stem}.{ext}"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        if ext == "svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text(encoding="utf-8").splitlines())+"\n", encoding="utf-8")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project-root", "runtime-root", "cohort-cache", "reference-report", "cache-dir", "output-dir"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    source = args.runtime_root / "training_source_v1"
    sys.path[:0] = [str(source / "src"), str(source / "scripts")]
    from foodcomp.research_r0 import ResearchData
    from foodcomp.research_no_foodname_v1 import numeric_only_training_view
    from analyze_macro_n28_representation_silhouette_v1 import build_pca

    validate_metric()
    old = json.loads((args.reference_report / "manifest.json").read_text(encoding="utf-8"))
    reference = json.loads((args.project_root / "paper/results/umap_shared_10_002_20261120/manifest.json").read_text(encoding="utf-8"))
    if old["status"] != "complete" or old["representation_pass"] != 2 or umap.__version__ != old["umap_version"]:
        raise ValueError("Incompatible representation reference")
    cohort = pd.read_csv(args.cohort_cache / "cohort.csv")
    rows = cohort.profile_index.to_numpy(np.int64)
    row_hash = hashlib.sha256(np.ascontiguousarray(rows).tobytes()).hexdigest()
    if len(rows) != 14451 or row_hash != old["cohort_sha256"]:
        raise ValueError("The exact 14,451-profile cohort changed")
    categories = list(old["plot_style"]["category_order_and_colors"])
    labels = cohort.category.to_numpy()
    codes = pd.Categorical(labels, categories=categories).codes
    if (codes < 0).any() or (cohort.observed_axes < 28).any():
        raise ValueError("Invalid category or coverage")
    food_path = args.cohort_cache / "second_pass_food_192d.npy"
    if sha(food_path) != old["embedding_sha256"]:
        raise ValueError("FOOD embedding changed")
    food = np.load(food_path)
    if food.shape != (14451, 192):
        raise ValueError("Invalid FOOD shape")
    baseline = pd.read_csv(args.cohort_cache / "umap_coordinates.csv.gz")
    if not np.array_equal(baseline.profile_index.to_numpy(), rows) or not np.array_equal(baseline.category.to_numpy(), labels):
        raise ValueError("Baseline coordinates are not aligned")
    base_xy = baseline[["umap_1", "umap_2"]].to_numpy(np.float32)
    args.cache_dir.mkdir(parents=True, exist_ok=False)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    figures = args.output_dir / "figures"
    figures.mkdir()
    (args.output_dir / "analysis_source.py").write_bytes(Path(__file__).read_bytes())
    cohort.to_csv(args.cache_dir / "cohort.csv", index=False)
    renderer = args.project_root / "paper/figures/build_results_overview_landscape_v1.py"
    spec = importlib.util.spec_from_file_location("paper_style", renderer)
    paper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(paper)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    base_params = dict(old["umap"])
    neighbours, min_distances = (10, 30, 75, 150), (0.0, 0.02, 0.1)
    extra_repulsion = [(2.0, 5), (4.0, 5), (1.0, 15), (2.0, 15)]
    manifest = {"status": "running", "stage": "building_controls", "profiles": len(rows), "dimensions": 192,
        "representation_pass": 2, "cohort_sha256": row_hash, "category_counts": old["category_counts"],
        "included_profiles": old["included_profiles"], "checkpoint_sha256": old["checkpoint_sha256"],
        "food_embedding_sha256": old["embedding_sha256"], "data_sha256": old["data_sha256"],
        "split_sha256": old["split_sha256"], "mask_sha256": old["mask_sha256"],
        "minimum_observed_axes": 28, "other_or_unlabelled_included": False, "base_umap": base_params,
        "umap_version": umap.__version__, "random_seed": reference["random_seed"],
        "grid": {"n_neighbors": neighbours, "min_dist": min_distances},
        "second_stage_repulsion_and_negative_sample_rate": extra_repulsion,
        "second_stage_anchor": "highest 2D mean binary one-versus-rest silhouette in the first grid",
        "ranking": ["mean_ovr_silhouette_2d", "macro_neighbor_purity_15_2d"],
        "metric_definition": "exact full-cohort six binary one-versus-rest silhouettes, averaged equally",
        "training_performed": False, "labels_used_for_umap_fitting": False,
        "labels_used_for_exploratory_layout_ranking": True, "profile_order_fixed": True,
        "original_representation_unchanged_during_grid": True,
        "paper_renderer_sha256": sha(renderer), "code_sha256": sha(Path(__file__)),
        "pca_builder_code_sha256": sha(source / "scripts/analyze_macro_n28_representation_silhouette_v1.py"),
        "metric_matches_sklearn_on_validation_arrays": True}
    write_json(args.output_dir / "manifest.json", manifest)
    started = time.monotonic()
    coordinates = {}
    parameters = {}
    records = []
    original_rows = []
    category_rows = []

    def draw(ax, xy, title):
        points = pd.DataFrame({"method": "current", "profile_index": rows,
            "category": labels, "umap_1": xy[:, 0], "umap_2": xy[:, 1]})
        paper.draw_umap(ax, points, "current", len(rows))
        ax.set_title(title, fontsize=11, weight="semibold", pad=10)

    def comparison(name, entries, subtitle):
        fig, axes = plt.subplots(1, len(entries), figsize=(4.1*len(entries), 4.7), facecolor="white", squeeze=False)
        for ax, (key, label) in zip(axes.flat, entries):
            draw(ax, coordinates[key], label)
        fig.suptitle(subtitle, fontsize=12, y=0.99)
        paper.category_legend(fig, (0.51, 0.065), 3)
        fig.subplots_adjust(left=0.035, right=0.985, bottom=0.23, top=0.88, wspace=.18)
        save_figure(fig, figures, name)

    def evaluate(key, values, params, phase, xy=None):
        case_started = time.monotonic()
        if xy is None:
            xy = umap.UMAP(**params).fit_transform(l2(values)).astype(np.float32)
        if xy.shape != (len(rows), 2) or not np.isfinite(xy).all():
            raise ValueError("Invalid UMAP coordinates: " + key)
        scores = binary_ovr_scores(xy, codes, "euclidean")
        record = {"setting": key, "phase": phase, **{k: params[k] for k in
            ["n_neighbors", "min_dist", "repulsion_strength", "negative_sample_rate", "spread"]},
            "mean_ovr_silhouette_2d": float(scores.mean()), "macro_neighbor_purity_15_2d": purity(xy, codes),
            "seconds": time.monotonic()-case_started}
        records.append(record)
        coordinates[key], parameters[key] = xy, dict(params)
        np.save(args.cache_dir / (key+"_xy.npy"), xy)
        category_rows.extend({"setting": key, "category": c, "silhouette_2d": float(s)} for c, s in zip(categories, scores))
        pd.DataFrame(records).to_csv(args.output_dir / "layout_metrics.csv", index=False)
        print(f"{key}: 2D OVR {record['mean_ovr_silhouette_2d']:.4f}, macro purity {record['macro_neighbor_purity_15_2d']:.4f}", flush=True)
        return record

    def best(candidates):
        return max(candidates, key=lambda r: (r["mean_ovr_silhouette_2d"], r["macro_neighbor_purity_15_2d"]))

    with threadpool_limits(limits=4):
        try:
            data = numeric_only_training_view(ResearchData(args.runtime_root / "rebuilt/development/v5"))
            if len(data.train) != 62040 or not np.array_equal(data.observed[rows].sum(1), cohort.observed_axes.to_numpy()):
                raise ValueError("PCA input data differ from the frozen cohort")
            print("Fitting 192-component PCA on all 62,040 training profiles", flush=True)
            all_pca, pca_fit = build_pca(data)
            pca = all_pca[rows]
            random = np.random.default_rng(reference["random_seed"]).normal(size=(len(rows), 192)).astype(np.float32)
            np.save(args.cache_dir / "pca_192d.npy", pca)
            np.save(args.cache_dir / "random_192d.npy", random)
            manifest["pca"] = {"fit_profiles": 62040, "fit_uses_training_only": True, "input_features": 458,
                "components": 192, "missing_values": "training observed normalized-value median including zeros",
                "standardization": "training-only StandardScaler on filled values, then append unstandardized observation indicators",
                "solver": "randomized", "iterated_power": 7,
                "explained_variance_fraction": float(pca_fit.explained_variance_ratio_.sum()),
                "embedding_sha256": sha(args.cache_dir / "pca_192d.npy")}
            manifest["random"] = {"distribution": "independent N(0,1), one 192D vector per fixed cohort profile",
                "embedding_sha256": sha(args.cache_dir / "random_192d.npy")}
            del all_pca, data, pca_fit
            for name, values in [("FoodFormer second pass", food), ("PCA", pca), ("Random", random)]:
                scores = binary_ovr_scores(values, codes, "cosine")
                original_rows.append({"method": name, "mean_ovr_cosine_silhouette_192d": float(scores.mean())})
                print(f"{name}: original-space OVR {scores.mean():.6f}", flush=True)
            pd.DataFrame(original_rows).to_csv(args.output_dir / "original_space_silhouettes.csv", index=False)
            evaluate("food_baseline", food, base_params, "baseline", base_xy)
            evaluate("pca_baseline", pca, base_params, "baseline")
            evaluate("random_baseline", random, base_params, "baseline")
            comparison("matched_baseline_controls", [("food_baseline", "FoodFormer second pass"), ("pca_baseline", "PCA"),
                ("random_baseline", "Random")], "Same 14,451 profiles | neighbours = 10, minimum distance = 0.02")
            for key, title in [("pca_baseline", "PCA"), ("random_baseline", "Random")]:
                fig, ax = plt.subplots(figsize=(7.2, 5.6), facecolor="white")
                draw(ax, coordinates[key], title)
                paper.category_legend(fig, (.51, .07), 3)
                fig.subplots_adjust(left=.075, right=.98, bottom=.23, top=.90)
                save_figure(fig, figures, key)
            manifest.update(stage="neighbour_distance_grid")
            write_json(args.output_dir / "manifest.json", manifest)
            grid_records = []
            grid_keys = {}
            for n in neighbours:
                for distance in min_distances:
                    if (n, distance) == (10, .02):
                        record = records[0]
                    else:
                        key = f"food_n{n}_d{distance:g}"
                        params = dict(base_params, n_neighbors=n, min_dist=distance)
                        record = evaluate(key, food, params, "neighbour_distance_grid")
                    grid_records.append(record)
                    grid_keys[n, distance] = record["setting"]
            anchor = best(grid_records)
            anchor_params = parameters[anchor["setting"]]
            manifest.update(stage="repulsion_grid", first_grid_best=anchor)
            write_json(args.output_dir / "manifest.json", manifest)
            repulsion_keys = []
            for strength, negative in extra_repulsion:
                key = f"food_repulsion{strength:g}_negative{negative}"
                params = dict(anchor_params, repulsion_strength=strength, negative_sample_rate=negative)
                evaluate(key, food, params, "repulsion_grid")
                repulsion_keys.append(key)
            food_records = [r for r in records if r["setting"].startswith("food_")]
            winner = best(food_records)
            winner_params = parameters[winner["setting"]]
            if winner["setting"] == "food_baseline":
                pca_best, random_best = "pca_baseline", "random_baseline"
            else:
                evaluate("pca_selected", pca, winner_params, "matched_selected_controls")
                evaluate("random_selected", random, winner_params, "matched_selected_controls")
                pca_best, random_best = "pca_selected", "random_selected"
            comparison("matched_selected_controls", [(winner["setting"], "FoodFormer second pass"), (pca_best, "PCA"),
                (random_best, "Random")], f"Same profiles | neighbours = {winner_params['n_neighbors']}, minimum distance = {winner_params['min_dist']:g}, repulsion = {winner_params['repulsion_strength']:g}")
            comparison("food_baseline_vs_selected", [("food_baseline", "Paper parameters"), (winner["setting"], "Selected exploratory layout")],
                "Second-pass FOOD | unchanged 192D representations and profiles")
            fig, axes = plt.subplots(4, 3, figsize=(14.4, 16), facecolor="white")
            indexed = {r["setting"]: r for r in records}
            for ri, n in enumerate(neighbours):
                for ci, distance in enumerate(min_distances):
                    key = grid_keys[n, distance]
                    draw(axes[ri, ci], coordinates[key], f"neighbours {n}, min distance {distance:g}\n2D OVR {indexed[key]['mean_ovr_silhouette_2d']:.4f}")
            paper.category_legend(fig, (.51, .025), 3)
            fig.subplots_adjust(left=.045, right=.985, top=.965, bottom=.075, hspace=.30, wspace=.18)
            save_figure(fig, figures, "food_neighbour_distance_grid", dpi=200)
            fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.7), facecolor="white")
            for ax, key in zip(axes.flat, repulsion_keys):
                r = indexed[key]
                draw(ax, coordinates[key], f"repulsion {r['repulsion_strength']:g}, negatives {r['negative_sample_rate']}\n2D OVR {r['mean_ovr_silhouette_2d']:.4f}")
            paper.category_legend(fig, (.51, .035), 3)
            fig.subplots_adjust(left=.055, right=.985, top=.95, bottom=.13, hspace=.27, wspace=.18)
            save_figure(fig, figures, "food_repulsion_grid", dpi=220)
            fig, ax = plt.subplots(figsize=(7.8, 6.2), facecolor="white")
            draw(ax, coordinates[winner["setting"]], "FoodFormer second-pass FOOD representation")
            paper.category_legend(fig, (.51, .07), 3)
            fig.subplots_adjust(left=.075, right=.98, bottom=.23, top=.90)
            save_figure(fig, figures, "food_selected")

            pd.DataFrame(category_rows).to_csv(args.output_dir / "layout_category_silhouettes.csv", index=False)
            ranked = pd.DataFrame(food_records).sort_values(["mean_ovr_silhouette_2d", "macro_neighbor_purity_15_2d"], ascending=False)
            ranked.insert(0, "rank", np.arange(1, len(ranked)+1))
            ranked.to_csv(args.output_dir / "food_layout_ranking.csv", index=False)
            all_points = []
            for key, xy in coordinates.items():
                all_points.append(pd.DataFrame({"setting": key, "point_id": np.arange(1, len(rows)+1), "category": labels,
                    "partition": cohort.partition, "umap_1": xy[:, 0], "umap_2": xy[:, 1]}))
            pd.concat(all_points, ignore_index=True).to_csv(args.output_dir / "umap_coordinates.csv.gz", index=False)
            manifest.update(status="complete", stage="complete", chosen_setting=winner, chosen_umap=winner_params,
                original_space_silhouettes=original_rows, layout_count=len(records), food_layout_count=len(food_records),
                original_192d_food_embedding_sha256_after=sha(food_path),
                elapsed_seconds=time.monotonic()-started)
            write_json(args.output_dir / "manifest.json", manifest)
            print("Selected layout:", json.dumps(winner), flush=True)
            print("All controls and UMAP settings complete", flush=True)
        except Exception as error:
            manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
            write_json(args.output_dir / "manifest.json", manifest)
            raise


if __name__ == "__main__":
    main()
