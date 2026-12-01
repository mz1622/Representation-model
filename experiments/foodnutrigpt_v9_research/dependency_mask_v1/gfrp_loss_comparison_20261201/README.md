# GFRP loss comparison

Results recorded on 1 December 2026 using the frozen V5 data and dependency mask.
The latest comparison adds supervision to the second FOOD representation while
retaining the original coefficients on the other three objectives.

## Objectives and checkpoint selection

`T1` and `T2` are target-token prediction losses from the two passes. `C1` and
`C2` predict the same hidden values from the first and second FOOD representations
through one shared GEPC decoder. Each loss is an axis-balanced MAE in normalized
log space. The second pass receives the detached first-pass FOOD representation.

Both runs start from the same original V5 epoch-20 checkpoint and train for
20 epochs. The checkpoint with the lowest internal-validation **second-pass
GEP MAE** is selected. Both comparisons select epoch 10. Model size, data,
normalization, masking, task sampling, and optimizer settings are unchanged.

| Metric | Original objective | Additional second-pass objective |
| --- | ---: | ---: |
| Loss | `0.5T1 + 0.5T2 + 0.25C1` | `0.5T1 + 0.5T2 + 0.25C1 + 0.25C2` |
| Internal-validation GEP MAE | 0.234450 | 0.235488 |
| External GEP MAE | 0.270703 | 0.273632 |
| External GEP RMSE | 0.511880 | 0.511684 |
| First-pass CLS silhouette | 0.111087 | 0.094679 |
| Second-pass CLS silhouette | 0.066630 | 0.088988 |

The added objective increases second-pass category separation, while first-pass
separation decreases. External GEP MAE increases by 1.08%. RMSE decreases by
0.04%. The original objective retains the lowest GEP MAE and the highest
single-pass CLS silhouette in this comparison.

The original objective was retrained for all 20 epochs. Both the selected and
final checkpoint files match the original files byte for byte. The extracted
first-pass CLS arrays also match exactly. See
[reproduction verification](reproduction_verification.json).

## Matched UMAP views

All panels use the same 1,634 external profiles with at least 28 observed
variables and labels in six food categories. The input is a 192-dimensional
representation normalized to unit length. Each representation is projected
separately with `n_neighbors=10`, `min_dist=0.02`, and Euclidean distance.
Category labels supply the colours. UMAP fitting receives representation vectors.
The displayed silhouettes are calculated in the original 192-dimensional
space using cosine distance, averaging six category-versus-rest scores.

![Original objective and additional C2 objective, both passes](figures/umap_loss_comparison.png)

[Vector version](figures/umap_loss_comparison.svg). Individual panels are also
available in [figures](figures/).

The training-fitted PCA and random controls use the same profiles, dimensions,
projection configuration, colours, and scoring rule.

![PCA and random controls](figures/umap_controls.png)

![Original-space category silhouettes](figures/silhouette_comparison.png)

## Evaluation and files

Prediction metrics cover the same 7,452 external profiles and 209,930 observed
profile-axis targets across all 187 prediction axes. MAE and RMSE are computed
within each axis in normalized log space, then averaged equally over axes.
The reported prediction readout is the second-pass target-token GEP head.

- [Latest comparison](comparison.csv) and [full result metadata](results.json).
- [Recent experiment ledger](recent_experiments.csv), including the earlier
  FOOD-only, sequential, mixed-loss, and four-term experiments. Each record
  identifies its prediction head and checkpoint selection criterion.
- Per-axis errors for the [original objective](original_axis_metrics.csv) and
  [additional C2 objective](quarter_c2_axis_metrics.csv).
- [Per-category silhouettes](category_silhouettes.csv) for both passes of the
  new model.
- [UMAP coordinates](umap_coordinates.csv.gz), containing anonymous point
  ordinals, category labels, and two-dimensional plotting coordinates.
- [Projection configuration and hashes](umap_manifest.json) and
  [training protocol](protocol.json).

This release contains derived analyses, figures, and code. Raw composition
records, model checkpoints, per-profile predictions, and 192-dimensional
embedding matrices remain outside the release.

## Reproducing the figures and training

From this directory, redraw the figures from the published coordinates with:

```bash
python code/build_umap.py --render-only . --output-dir rerendered_figures
```

The [source snapshot](code/snapshot/) contains the exact training entry points
and their local Python dependencies. [Hashes](code/snapshot_manifest.json)
identify the captured files. Training requires the approved local prepared data,
dependency-mask manifest, and original V5 checkpoint identified by
[protocol.json](protocol.json).

Use `code/snapshot/scripts/run_original_gfrp_reproduction_v1.py` for the
three-term objective and `code/snapshot/scripts/run_original_gfrp_quarter_c2_v1.py`
for the additional C2 objective. Both accept:

```text
--data-dir PREPARED_DATA_DIRECTORY
--policy-manifest DEPENDENCY_MASK_MANIFEST
--parent-checkpoint ORIGINAL_V5_CHECKPOINT
--output-dir NEW_OUTPUT_DIRECTORY
--epochs 20 --learning-rate 0.0001 --mvc-weight 0.25
--tasks-per-epoch 337048 --eval-batch-size 512 --device cuda
```

The actual continuation learning rate is `0.0001`, recorded separately from the
legacy configuration field inherited from the preceding training stage.
