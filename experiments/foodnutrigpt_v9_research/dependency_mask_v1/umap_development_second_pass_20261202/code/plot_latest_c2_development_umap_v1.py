"""Plot second-pass FOOD states for all eligible development profiles."""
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
from threadpoolctl import threadpool_limits
import torch
import umap


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime-root", "project-root", "cache-dir", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    source = args.runtime_root / "training_source_v1"
    sys.path[:0] = [str(source / "src"), str(source / "scripts")]
    from foodcomp.research_r0 import ResearchData
    from foodcomp.research_no_foodname_v1 import numeric_only_training_view
    from foodcomp.dependency_mask_analysis_v1 import extract_food_embeddings, load_dependency_model
    from foodcomp.foodex2_umap_v1 import assign_foodex2_labels
    from analyze_gepc_global_macro_umap_v1 import CATEGORY_ORDER, LEVEL1_TO_CATEGORY

    data_dir = args.runtime_root / "rebuilt/development/v5"
    split_path = args.runtime_root / "rebuilt/data/splits/global_foodnutrigpt_balanced_source_category_split_v5/splits.json"
    policy_path = args.runtime_root / "verified/dependency_mask/manifest.json"
    checkpoint_path = args.runtime_root / "training_original_gfrp_quarter_c2_20261201_v1/mvc_best_validation.pt"
    checkpoint_hash = "3cd4c21056cc2d9533057c18807f87a817de8dd6b20bd1e95fe87b1bb903602d"
    reference = json.loads((args.project_root / "paper/results/umap_shared_10_002_20261120/manifest.json").read_text(encoding="utf-8"))
    for key, path in (("data_sha256", data_dir / "manifest.json"),
                      ("split_sha256", split_path), ("mask_sha256", policy_path)):
        if digest(path) != reference[key]:
            raise ValueError("Frozen benchmark differs: " + key)
    if digest(checkpoint_path) != checkpoint_hash:
        raise ValueError("Latest checkpoint changed")
    if umap.__version__ != reference["umap_version"]:
        raise ValueError("UMAP version differs from the paper")

    renderer_path = args.project_root / "paper/figures/build_results_overview_landscape_v1.py"
    spec = importlib.util.spec_from_file_location("paper_umap_style", renderer_path)
    paper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(paper)
    if [name for name, _ in paper.CATEGORIES] != list(CATEGORY_ORDER):
        raise ValueError("Paper category order differs from the label mapping")

    data = numeric_only_training_view(ResearchData(data_dir, "quarantined"))
    if len(data.train) != 62040 or len(data.validation) != 7431 or len(data.profiles) != 69471:
        raise ValueError("Unexpected training or internal validation partition")
    development = np.sort(np.concatenate([data.train, data.validation]))
    if not np.array_equal(development, np.arange(len(data.profiles))):
        raise ValueError("Development indices do not cover the two intended splits")
    assigned = assign_foodex2_labels(data.profiles)
    categories = assigned.foodex2_level1.map(LEVEL1_TO_CATEGORY)
    observed = data.observed.sum(axis=1)
    eligible = categories.isin(CATEGORY_ORDER).to_numpy() & (observed >= 28)
    rows = development[eligible[development]]
    if len(rows) != 14451 or (observed[rows] < 28).any():
        raise ValueError("Unexpected eligible development cohort")
    cohort = pd.DataFrame({
        "profile_index": rows,
        "partition": data.profiles.iloc[rows].partition.to_numpy(),
        "category": categories.iloc[rows].to_numpy(),
        "observed_axes": observed[rows],
        "label_provenance": assigned.iloc[rows].label_provenance.to_numpy(),
    })
    counts = pd.crosstab(cohort.category, cohort.partition).reindex(CATEGORY_ORDER, fill_value=0)
    counts = counts.rename(columns={"validation": "internal_validation"})
    counts["total"] = counts.sum(axis=1)
    if counts["train"].sum() != 12804 or counts["internal_validation"].sum() != 1647:
        raise ValueError("Eligible split counts differ")

    args.cache_dir.mkdir(parents=True, exist_ok=False)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    cohort.to_csv(args.cache_dir / "cohort.csv", index=False)
    counts.to_csv(args.output_dir / "category_counts.csv", index_label="category")
    (args.output_dir / "analysis_source.py").write_bytes(Path(__file__).read_bytes())
    started = time.monotonic()
    manifest = {
        "status": "running", "stage": "extracting_second_pass_food",
        "checkpoint_sha256": checkpoint_hash, "checkpoint_epoch": 10,
        "pretraining_loss": "0.5T1+0.5T2+0.25C1+0.25C2",
        "representation_pass": 2, "dimensions": 192,
        "training_performed": False,
        "available_profiles": {"train": 62040, "internal_validation": 7431},
        "included_profiles": {"train": 12804, "internal_validation": 1647, "total": 14451},
        "selection": "All training and internal validation profiles with at least 28 observed axes and a paper six-category label",
        "minimum_observed_axes": 28, "measured_zeros_count_as_observed": True,
        "other_or_unlabelled_profiles_included": False,
        "external_validation_profiles_included": False,
        "input": "All observed numerical axis/value tokens and FOOD, with no target query tokens",
        "normalization": "Frozen positive-median scales fitted on training profiles only",
        "dropout_during_extraction": False,
        "category_mapping": "Existing FoodEx2 crosswalk and the paper six macro categories",
        "label_assignment_scope": "Training and internal validation metadata only",
        "category_counts": counts["total"].to_dict(),
        "cohort_sha256": hashlib.sha256(np.ascontiguousarray(rows).tobytes()).hexdigest(),
        "umap": reference["umap"], "umap_version": umap.__version__,
        "preprocessing": "Per-profile L2 normalization of the 192D FOOD representation",
        "labels_used_for_umap_fitting": False,
        "paper_renderer": "paper/figures/build_results_overview_landscape_v1.py",
        "paper_renderer_sha256": digest(renderer_path),
        "plot_style": {"point_size": 3.0, "alpha": 0.75, "equal_aspect": True,
                       "category_order_and_colors": dict(paper.CATEGORIES)},
        "code_sha256": digest(Path(__file__)),
        "label_code_sha256": digest(source / "src/foodcomp/foodex2_umap_v1.py"),
        "macro_mapping_code_sha256": digest(source / "scripts/analyze_gepc_global_macro_umap_v1.py"),
        "data_sha256": reference["data_sha256"], "split_sha256": reference["split_sha256"],
        "mask_sha256": reference["mask_sha256"],
    }
    write_json(args.output_dir / "manifest.json", manifest)
    try:
        torch.set_num_threads(4)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.4)
        model, checkpoint, _ = load_dependency_model(checkpoint_path, data, policy_path, device)
        if checkpoint["completed_epoch"] != 10:
            raise ValueError("Unexpected checkpoint epoch")
        print(f"Extracting second-pass FOOD states for {len(rows):,} profiles", flush=True)
        with threadpool_limits(limits=4):
            values = extract_food_embeddings(model, data, rows, device, batch_size=128, forward_pass=2)
        if values.shape != (len(rows), 192) or model.training:
            raise ValueError("Unexpected embedding shape or extraction mode")
        np.save(args.cache_dir / "second_pass_food_192d.npy", values)
        manifest.update(stage="fitting_umap", embedding_sha256=digest(args.cache_dir / "second_pass_food_192d.npy"))
        write_json(args.output_dir / "manifest.json", manifest)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        normalized = (values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)).astype(np.float32)
        print("Second-pass extraction complete; fitting the paper UMAP configuration", flush=True)
        with threadpool_limits(limits=4):
            xy = umap.UMAP(**reference["umap"]).fit_transform(normalized).astype(np.float32)
        if xy.shape != (len(rows), 2) or not np.isfinite(xy).all():
            raise ValueError("UMAP did not return finite coordinates for every profile")
        coordinates = cohort[["profile_index", "partition", "category"]].assign(umap_1=xy[:, 0], umap_2=xy[:, 1])
        coordinates.to_csv(args.cache_dir / "umap_coordinates.csv.gz", index=False)
        public = coordinates.drop(columns="profile_index")
        public.insert(0, "point_id", np.arange(1, len(public) + 1))
        public.to_csv(args.output_dir / "umap_coordinates.csv.gz", index=False)

        plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
        fig, ax = plt.subplots(figsize=(7.8, 6.2), facecolor="white")
        paper.draw_umap(ax, coordinates.assign(method="latest_second"), "latest_second", len(rows))
        ax.set_title("FoodFormer: second-pass FOOD representation", fontsize=11, weight="semibold", pad=10)
        fig.text(0.52, 0.915, "Training and internal validation (n = 14,451)", ha="center", fontsize=9)
        paper.category_legend(fig, (0.51, 0.075), 3)
        fig.subplots_adjust(left=0.075, right=0.98, bottom=0.23, top=0.87)
        files = []
        for extension in ("png", "svg", "pdf"):
            target = args.output_dir / ("second_pass_train_internal_n28." + extension)
            fig.savefig(target, dpi=300, bbox_inches="tight")
            if extension == "svg":
                target.write_text("\n".join(line.rstrip() for line in target.read_text(encoding="utf-8").splitlines()) + "\n", encoding="utf-8")
            files.append({"filename": target.name, "sha256": digest(target)})
        plt.close(fig)
        if digest(checkpoint_path) != checkpoint_hash:
            raise ValueError("Checkpoint changed during analysis")
        manifest.update(status="complete", stage="complete", figures=files,
                        elapsed_seconds=time.monotonic() - started,
                        coordinates_sha256=digest(args.output_dir / "umap_coordinates.csv.gz"))
        write_json(args.output_dir / "manifest.json", manifest)
        print(counts.to_string(), flush=True)
        print("Completed second-pass UMAP", flush=True)
    except Exception as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        write_json(args.output_dir / "manifest.json", manifest)
        raise


if __name__ == "__main__":
    main()
