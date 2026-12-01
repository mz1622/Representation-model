#!/usr/bin/env python3
"""Evaluate sparse inputs on a fixed balanced-split panel covering all 187 targets."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import joblib
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from foodcomp.dependency_mask_analysis_v1 import (
    checkpoint_metadata, dependency_visible, load_dependency_model,
    predict_normalized,
)
from foodcomp.dependency_mask_v1 import DependencyMaskPolicy
from foodcomp.research_dependency_mask_v1 import (
    attach_complete_test, dense_features, make_baseline, score_profile_axis_macro,
)
from foodcomp.research_no_foodname_v1 import inverse_values, numeric_only_training_view
from foodcomp.research_r0 import ResearchData, digest, write_json
from run_dependency_mask_sparse_observation_v2 import baseline_predict, sparse_visible

VERSION = "balanced_dependency_sparse_all_targets_v1"
SEED = 20261116
BUDGETS = (5, 10, 20, 40, "all")
MAX_TASKS_PER_TARGET = 120


def visible_for_repeat(full_visible, budget, repeat):
    seed = 20261027 + 1_000 * (repeat + 2) + (0 if budget == "all" else int(budget))
    return sparse_visible(full_visible, budget, seed)


def score(data, jobs, values):
    prediction = jobs[["profile_index", "axis_index"]].copy()
    prediction["prediction"] = inverse_values(
        values, data.scale[jobs.axis_index.to_numpy(dtype=np.int64)]
    )
    metrics, _, _ = score_profile_axis_macro(data, jobs, prediction)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "data-dir", "frozen-data-dir", "split-path", "policy-manifest",
        "gfrp-checkpoint", "baseline-dir", "output-dir",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--cfe-checkpoint", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--eval-batch-size", type=int, default=512)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True)
    started = time.monotonic()
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    torch.set_num_threads(4)

    data = numeric_only_training_view(ResearchData(args.data_dir, "quarantined"))
    policy = DependencyMaskPolicy(data.axes)
    gfrp, gfrp_meta, _ = load_dependency_model(
        args.gfrp_checkpoint, data, args.policy_manifest, device
    )
    if gfrp_meta.get("stage") != "mvc":
        raise ValueError("Expected a validation-selected GFRP checkpoint")
    neural_models = {"FoodFormer-GFRP": gfrp}
    cfe_checkpoint = {}
    if args.cfe_checkpoint:
        cfe, cfe_meta, _ = load_dependency_model(args.cfe_checkpoint, data, args.policy_manifest, device)
        if cfe_meta.get("stage") != "cce":
            raise ValueError("Expected a validation-selected CFE checkpoint")
        neural_models["FoodFormer-CFE"] = cfe
        cfe_checkpoint["cfe_checkpoint"] = checkpoint_metadata(args.cfe_checkpoint, cfe_meta)

    baseline_manifest = json.loads(
        (args.baseline_dir / "manifest.json").read_text(encoding="utf-8")
    )
    if baseline_manifest["status"] != "complete":
        raise ValueError("Balanced baseline run is incomplete")
    for key, expected in (
        ("data_sha256", digest(args.data_dir / "manifest.json")),
        ("frozen_split_sha256", digest(args.split_path)),
        ("mask_policy_manifest_sha256", digest(args.policy_manifest)),
    ):
        if baseline_manifest[key] != expected:
            raise ValueError(f"Baseline {key} does not match this panel")
    from foodcomp.research_no_foodname_v1 import Config
    config = Config(**baseline_manifest["config"])

    _, all_jobs, external_audit = attach_complete_test(
        data, args.frozen_data_dir, args.split_path
    )
    all_jobs = all_jobs.sort_values(
        ["profile_index", "axis_index"]
    ).reset_index(drop=True)
    all_rows = all_jobs.profile_index.to_numpy(dtype=np.int64)
    all_axes = all_jobs.axis_index.to_numpy(dtype=np.int64)
    eligible = dependency_visible(data, policy, all_rows, all_axes).sum(axis=1) >= 5
    eligible_jobs = all_jobs.loc[eligible].reset_index(drop=True)
    selected = []
    rng = np.random.default_rng(SEED)
    for axis in sorted(map(int, data.targets)):
        candidates = np.flatnonzero(eligible_jobs.axis_index.to_numpy() == axis)
        if not len(candidates):
            raise ValueError(f"No eligible external task for target {axis}")
        chosen = rng.choice(
            candidates, min(MAX_TASKS_PER_TARGET, len(candidates)), replace=False
        )
        selected.extend(chosen.tolist())
    jobs = eligible_jobs.iloc[selected].sort_values(
        ["profile_index", "axis_index"]
    ).reset_index(drop=True)
    if jobs.axis_index.nunique() != 187 or jobs.duplicated(
        ["profile_index", "axis_index"]
    ).any():
        raise ValueError("Balanced sparse panel does not cover 187 unique targets")
    jobs[["profile_index", "axis_index"]].to_csv(
        args.output_dir / "job_keys.csv", index=False
    )
    rows = jobs.profile_index.to_numpy(dtype=np.int64)
    axes = jobs.axis_index.to_numpy(dtype=np.int64)
    full_visible = dependency_visible(data, policy, rows, axes)
    if (full_visible.sum(axis=1) < 5).any():
        raise ValueError("Panel contains a task with fewer than five visible inputs")
    support = jobs.groupby("axis_index").size()

    manifest = {
        "status": "running", "version": VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "code_sha256": digest(Path(__file__)),
        "data_sha256": digest(args.data_dir / "manifest.json"),
        "split_sha256": digest(args.split_path),
        "policy_sha256": digest(args.policy_manifest),
        "baseline_manifest_sha256": digest(args.baseline_dir / "manifest.json"),
        **cfe_checkpoint,
        "gfrp_checkpoint": checkpoint_metadata(args.gfrp_checkpoint, gfrp_meta),
        "panel_selection": (
            "all 187 targets; dependency mask first; at least five visible "
            "measurements; up to 120 tasks per target selected by fixed seed "
            "before prediction"
        ),
        "selection_seed": SEED,
        "external_panel": external_audit,
        "eligible_external_tasks": int(len(eligible_jobs)),
        "selected_tasks": int(len(jobs)),
        "selected_profiles": int(jobs.profile_index.nunique()),
        "target_support": {str(k): int(v) for k, v in support.items()},
        "budgets": list(BUDGETS), "finite_budget_repeats": 3,
        "context_seed_rule": "20261027 + 1000 * (repeat + 2) + budget",
        "baseline_config": asdict(config),
        "no_test_outcome_used_for_selection": True,
    }
    write_json(args.output_dir / "manifest.json", manifest)
    print(
        f"Selected {len(jobs):,} tasks from {jobs.profile_index.nunique():,} "
        f"profiles across 187 targets", flush=True
    )

    models = {"RF": {}, "XGBoost": {}, "KNN": {}}
    cache_root = args.baseline_dir / "local_transfer_estimators"
    for method, label in (("rf", "RF"), ("xgb", "XGBoost"), ("knn", "KNN")):
        for number, axis in enumerate(sorted(map(int, data.targets)), 1):
            train = data.train[data.observed[data.train, axis]]
            train_axis = np.full(len(train), axis, dtype=np.int64)
            y = data.values[train, axis]
            weight = data.weights[train, axis]
            cache = cache_root / method / f"{axis}.joblib"
            if method != "knn" and cache.is_file():
                estimator = joblib.load(cache)
            else:
                x_train = dense_features(data, train, train_axis, policy)
                estimator = make_baseline(method, axis, config)
                if method == "knn":
                    estimator.set_params(
                        n_neighbors=min(config.knn_neighbors, len(train))
                    )
                    estimator.fit(x_train, y)
                else:
                    estimator.fit(
                        x_train, y, sample_weight=weight / weight.mean()
                    )
            if method == "knn":
                models[label][axis] = (estimator, y, weight)
            else:
                if hasattr(estimator, "n_jobs"):
                    estimator.n_jobs = 1
                models[label][axis] = estimator
            if number % 10 == 0 or number == len(data.targets):
                print(f"fit/load {label} {number}/187", flush=True)

    records = []
    for budget in BUDGETS:
        repeats = (-1,) if budget == "all" else (0, 1, 2)
        for repeat in repeats:
            visible = visible_for_repeat(full_visible, budget, repeat)
            for label, neural_model in neural_models.items():
                value = predict_normalized(
                    neural_model, data, rows, axes, visible, device,
                    args.eval_batch_size, two_pass=True,
                )
                records.append({
                    "method": label, "visible_budget": str(budget),
                    "repeat": repeat,
                    "mean_visible": float(visible.sum(axis=1).mean()),
                    **score(data, jobs, value),
                })
            for label, method in (
                ("Random forest", "rf"), ("XGBoost", "xgb"),
                ("K nearest neighbours", "knn"),
            ):
                value = baseline_predict(
                    models[{"Random forest": "RF", "XGBoost": "XGBoost",
                            "K nearest neighbours": "KNN"}[label]],
                    method, data, rows, axes, visible,
                )
                records.append({
                    "method": label, "visible_budget": str(budget),
                    "repeat": repeat,
                    "mean_visible": float(visible.sum(axis=1).mean()),
                    **score(data, jobs, value),
                })
            pd.DataFrame(records).to_csv(
                args.output_dir / "runs_partial.csv", index=False
            )
            print(f"budget={budget} repeat={repeat} complete", flush=True)

    runs = pd.DataFrame(records)
    runs.to_csv(args.output_dir / "runs.csv", index=False)
    summary = runs.groupby(["method", "visible_budget"], as_index=False).agg(
        macro_scaled_log_mae_mean=("macro_scaled_log_mae", "mean"),
        macro_scaled_log_mae_sd=("macro_scaled_log_mae", "std"),
        mean_visible=("mean_visible", "mean"),
        repeats=("repeat", "size"),
    )
    summary.to_csv(args.output_dir / "summary.csv", index=False)
    manifest.update(
        status="complete", elapsed_seconds=time.monotonic() - started,
        summary=json.loads(summary.to_json(orient="records")),
    )
    write_json(args.output_dir / "manifest.json", manifest)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
