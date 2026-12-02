#!/usr/bin/env python3
"""Focused representation audit for the six FoodEx2 macro categories.

The evaluation panel contains only held-out validation profiles with at least
28 observed composition axes.  It is balanced to the smallest retained class.
Only two projection-free metrics are produced: the six-class cosine silhouette
and the mean balanced one-vs-rest cosine silhouette.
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
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from foodcomp.foundation_representation_evidence_v1 import (  # noqa: E402
    balanced_panel_indices,
    multiclass_cosine_silhouette,
    one_vs_rest_silhouettes,
)
from foodcomp.research_no_foodname_v1 import numeric_only_training_view  # noqa: E402
from foodcomp.research_r0 import ResearchData  # noqa: E402
from analyze_gepc_global_macro_umap_v1 import (  # noqa: E402
    CATEGORY_ORDER,
    OTHER,
    macro_labels,
)


SEED = 20261115
MIN_OBSERVED_AXES = 28
PCA_DIMENSIONS = 192
OVR_REPEATS = 20


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_embedding(path: Path, expected_rows: int) -> np.ndarray:
    values = np.load(path, mmap_mode="r")
    if values.shape != (expected_rows, PCA_DIMENSIONS):
        raise ValueError(
            f"{path} has shape {values.shape}; expected "
            f"{(expected_rows, PCA_DIMENSIONS)}"
        )
    if not np.isfinite(values).all():
        raise ValueError(f"{path} contains non-finite entries")
    return values


def build_pca(data) -> tuple[np.ndarray, PCA]:
    """Fit the dimension-matched PCA baseline on training profiles only."""
    observed_train = np.where(
        data.observed[data.train], data.values[data.train], np.nan
    )
    medians = np.nanmedian(observed_train, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0).astype(np.float32)
    filled = np.where(data.observed, data.values, medians).astype(np.float32)
    scaler = StandardScaler().fit(filled[data.train])
    standardized = scaler.transform(filled).astype(np.float32)
    values_and_mask = np.concatenate(
        (standardized, data.observed.astype(np.float32)), axis=1
    )
    pca = PCA(
        n_components=PCA_DIMENSIONS,
        svd_solver="randomized",
        random_state=SEED,
        iterated_power=7,
    ).fit(values_and_mask[data.train])
    return pca.transform(values_and_mask).astype(np.float32), pca


def score(values: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    ovr = one_vs_rest_silhouettes(
        values,
        labels,
        CATEGORY_ORDER,
        repeats=OVR_REPEATS,
        seed=SEED,
    )
    return {
        "six_class_cosine_silhouette": multiclass_cosine_silhouette(
            values, labels
        ),
        "mean_one_vs_rest_cosine_silhouette": float(
            ovr.silhouette_cosine.mean()
        ),
    }


def selection_score(metrics: dict[str, float]) -> float:
    """Equal-weight the two predeclared metrics when choosing a forward pass."""
    return 0.5 * (
        metrics["six_class_cosine_silhouette"]
        + metrics["mean_one_vs_rest_cosine_silhouette"]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--cce-first", type=Path, required=True)
    parser.add_argument("--cce-second", type=Path, required=True)
    parser.add_argument("--gepc-first", type=Path, required=True)
    parser.add_argument("--gepc-second", type=Path, required=True)
    parser.add_argument("--random-repeats", type=int, default=100)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    if args.random_repeats < 2:
        raise ValueError("--random-repeats must be at least two")
    args.output_dir.mkdir(parents=True)

    data = numeric_only_training_view(ResearchData(args.data_dir, "quarantined"))
    profiles = data.profiles.reset_index(drop=True)
    categories = macro_labels(profiles).gepc_macro_category.astype(str).to_numpy()
    validation_mask = np.zeros(len(profiles), dtype=bool)
    validation_mask[data.validation] = True
    observed_count = data.observed.sum(axis=1)
    eligible = (
        validation_mask
        & (observed_count >= MIN_OBSERVED_AXES)
        & (categories != OTHER)
    )
    panel_rows, profiles_per_class = balanced_panel_indices(
        categories,
        eligible,
        CATEGORY_ORDER,
        cap_per_class=None,
        seed=SEED,
    )
    panel_labels = categories[panel_rows]

    distribution = pd.DataFrame({
        "category": list(CATEGORY_ORDER),
        "eligible_validation_profiles": [
            int(np.count_nonzero(eligible & (categories == category)))
            for category in CATEGORY_ORDER
        ],
        "balanced_panel_profiles": profiles_per_class,
    })
    distribution.to_csv(args.output_dir / "category_distribution.csv", index=False)

    embedding_paths = {
        "V5+CCE first": args.cce_first,
        "V5+CCE second": args.cce_second,
        "V5+GEPC first": args.gepc_first,
        "V5+GEPC second": args.gepc_second,
    }
    embeddings = {
        name: load_embedding(path, len(profiles))
        for name, path in embedding_paths.items()
    }

    candidate_rows: list[dict[str, object]] = []
    candidate_metrics: dict[str, dict[str, float]] = {}
    for name, values in embeddings.items():
        print(f"scoring {name}", flush=True)
        current = score(np.asarray(values[panel_rows]), panel_labels)
        candidate_metrics[name] = current
        candidate_rows.append({
            "candidate": name,
            "forward": "first" if name.endswith("first") else "second",
            **current,
            "selection_score": selection_score(current),
        })

    selected: dict[str, str] = {}
    for family in ("V5+CCE", "V5+GEPC"):
        choices = [f"{family} first", f"{family} second"]
        # Predeclared primary rule: larger equal-weight mean of both metrics.
        # Tie-break: larger six-class silhouette, then first pass.
        selected[family] = max(
            choices,
            key=lambda name: (
                selection_score(candidate_metrics[name]),
                candidate_metrics[name]["six_class_cosine_silhouette"],
                name.endswith("first"),
            ),
        )
    for row in candidate_rows:
        row["selected"] = row["candidate"] in selected.values()
    selection_audit = pd.DataFrame(candidate_rows)
    selection_audit.to_csv(args.output_dir / "selection_audit.csv", index=False)

    print("fitting train-only PCA-192 baseline", flush=True)
    pca_values, pca = build_pca(data)
    pca_metrics = score(pca_values[panel_rows], panel_labels)

    print("estimating Random-192 null mean", flush=True)
    random_rows = []
    for repeat in range(args.random_repeats):
        random_values = np.random.default_rng(SEED + 1_000 + repeat).normal(
            size=(len(panel_rows), PCA_DIMENSIONS)
        ).astype(np.float32)
        current = score(random_values, panel_labels)
        random_rows.append({"repeat": repeat, **current})
    random_null = pd.DataFrame(random_rows)
    random_null.to_csv(args.output_dir / "random_null.csv", index=False)
    random_metrics = {
        column: float(random_null[column].mean())
        for column in (
            "six_class_cosine_silhouette",
            "mean_one_vs_rest_cosine_silhouette",
        )
    }

    final_rows = []
    for family in ("V5+CCE", "V5+GEPC"):
        candidate = selected[family]
        final_rows.append({
            "method": family,
            "selected_forward": candidate.rsplit(" ", 1)[-1],
            "dimensions": PCA_DIMENSIONS,
            "profiles": len(panel_rows),
            "profiles_per_class": profiles_per_class,
            **candidate_metrics[candidate],
        })
    final_rows.extend((
        {
            "method": "PCA-192",
            "selected_forward": "",
            "dimensions": PCA_DIMENSIONS,
            "profiles": len(panel_rows),
            "profiles_per_class": profiles_per_class,
            **pca_metrics,
        },
        {
            "method": "Random-192",
            "selected_forward": f"mean of {args.random_repeats} draws",
            "dimensions": PCA_DIMENSIONS,
            "profiles": len(panel_rows),
            "profiles_per_class": profiles_per_class,
            **random_metrics,
        },
    ))
    final_metrics = pd.DataFrame(final_rows)
    final_metrics.to_csv(args.output_dir / "metrics.csv", index=False)

    random_intervals = {}
    for column in random_metrics:
        lower, upper = np.quantile(random_null[column], [0.025, 0.975])
        random_intervals[column] = [float(lower), float(upper)]
    manifest = {
        "status": "complete",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "evaluation_partition": "held-out validation",
        "category_definition": "six FoodEx2 macro categories used by the new GEPC UMAP analysis",
        "categories": list(CATEGORY_ORDER),
        "minimum_observed_axes": MIN_OBSERVED_AXES,
        "eligible_validation_profiles": int(eligible.sum()),
        "balanced_panel_profiles": int(len(panel_rows)),
        "profiles_per_class": int(profiles_per_class),
        "metrics": [
            "six_class_cosine_silhouette",
            "mean_one_vs_rest_cosine_silhouette",
        ],
        "one_vs_rest_repeats": OVR_REPEATS,
        "forward_selection": {
            "rule": "maximize the equal-weight mean of the two reported metrics; tie-break on six-class silhouette, then first pass",
            "warning": "first/second selection and final reporting use the same validation panel, so the selected rows are exploratory rather than an independent confirmatory estimate",
            "selected": selected,
        },
        "pca": {
            "dimensions": PCA_DIMENSIONS,
            "fit_partition": "training only",
            "input": "252 train-median-imputed standardized values plus 252 visibility indicators",
            "explained_variance_ratio_sum": float(pca.explained_variance_ratio_.sum()),
        },
        "random": {
            "dimensions": PCA_DIMENSIONS,
            "distribution": "independent standard Gaussian",
            "repeats": args.random_repeats,
            "reported_value": "mean over repeats",
            "central_95_percent_interval": random_intervals,
        },
        "embedding_files": {
            name: {"path": str(path), "sha256": sha256(path)}
            for name, path in embedding_paths.items()
        },
        "label_use": "FoodEx2 macro labels are used only for evaluation, never as representation inputs",
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    selected_text = ", ".join(
        f"{family}: {candidate.rsplit(' ', 1)[-1]}"
        for family, candidate in selected.items()
    )
    readme = f"""# Six-class n=28 representation silhouette audit

This focused audit uses only held-out validation profiles assigned to one of
the six new FoodEx2 macro categories and having at least 28 observed axes.
The panel is balanced to {profiles_per_class} profiles per category
({len(panel_rows)} total). Labels are evaluation metadata only.

Only two projection-free metrics are reported in `metrics.csv`:

- six-class cosine silhouette;
- mean balanced one-vs-rest cosine silhouette (20 negative resamples).

The selected forwards are {selected_text}. Selection maximizes the equal-weight
mean of the two reported metrics. Because selection and reporting use the same
validation panel, this comparison is exploratory. `selection_audit.csv` records
both candidate forwards, and `random_null.csv` records all random draws.
"""
    (args.output_dir / "README.md").write_text(readme, encoding="utf-8")

    print(final_metrics.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
