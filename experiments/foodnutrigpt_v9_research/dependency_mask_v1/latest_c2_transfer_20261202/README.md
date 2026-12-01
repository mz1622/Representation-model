# FoodFormer: fewer observations and Taiwan transfer

This release evaluates the latest FoodFormer checkpoint on sparse composition profiles and on the independent Taiwan panel. It contains aggregate results, figures, per-axis metrics, training loss histories, and source code. Model weights, raw food data, profile identifiers, and individual predictions are excluded.

## Model and metrics

The checkpoint was trained from V5 with `0.5T1 + 0.5T2 + 0.25C1 + 0.25C2`, where `T` is target-token completion and `C` is prediction from the FOOD representation. Epoch 10 was selected by internal validation GEP MAE. Every prediction in this release uses the **second-pass target-token GEP output**.

Checkpoint SHA256: `3cd4c21056cc2d9533057c18807f87a817de8dd6b20bd1e95fe87b1bb903602d`.

MAE and RMSE are computed in the existing normalized log space. The training scale for each variable is its positive training median. For each prediction, `d = log(1 + prediction / scale) - log(1 + reference / scale)`. MAE averages absolute errors within each axis before taking the equal-weight mean across axes. RMSE takes the square root of mean squared error within each axis, then averages across axes. All methods use the common benchmark scoring scales and dependency masking policy.

## Prediction with fewer observations

All 7,452 external validation profiles and all 209,930 observed target jobs are retained, covering 187 target axes. Each finite budget caps the number of visible values after dependency masking. Profiles with fewer available observations keep all available values. Each finite budget is evaluated with three mask draws, and the table reports the mean of the three macro metrics. The `all` setting uses the complete available context and reproduces this checkpoint's main result exactly.

| Unmasked values number | MAE | RMSE |
| --- | ---: | ---: |
| 5 | 0.516408 | 0.839474 |
| 10 | 0.430074 | 0.734240 |
| 20 | 0.356849 | 0.637513 |
| 40 | 0.298398 | 0.551002 |
| all | 0.273632 | 0.511684 |

![Prediction with fewer observations](figures/fewer_observations.png)

The latest model has lower MAE than RF, XGBoost, and KNN at every budget. With at most five visible values, the best baseline is KNN at 0.663320, compared with 0.516408 for FoodFormer. With all available values, XGBoost scores 0.278982, compared with 0.273632 for FoodFormer. The complete comparison is in [fewer_observations_comparison.csv](fewer_observations_comparison.csv). Baseline RMSE values for the finite budgets were not available in the matched prior artifacts, so the sparse baseline plot compares MAE.

## Taiwan zero-shot and few-shot

The frozen Taiwan test panel contains 500 deduplicated profiles and 29,814 observed targets across 80 mapped axes. The current verified exclusion ledger contains 691 eligible profiles, leaving 191 profiles outside the fixed test panel for few-shot learning. The fixed test panel and the nested 8, 32, and 128-profile subsets match the previous analysis.

Each few-shot run starts independently from the same pretrained checkpoint and trains for 20 epochs. Fine-tuning follows the existing FoodFormer protocol: `0.5T1 + 0.5T2`, AdamW, learning rate `1e-4`, weight decay `1e-4`, batch size 128, and gradient norm clipping at 1. The GEPC auxiliary objective is not used during downstream fine-tuning. Training scales remain frozen. Results use the final epoch, and the test panel is not used for optimization or checkpoint selection.

| Few-shot profiles | MAE | RMSE |
| --- | ---: | ---: |
| 0 | 0.191615 | 0.365461 |
| 8 | 0.185222 | 0.364554 |
| 32 | 0.180396 | 0.356227 |
| 128 | 0.170735 | 0.345720 |

![Taiwan zero-shot and few-shot](figures/taiwan_zero_few_shot.png)

Fine-tuning on 128 local profiles reduces MAE by 10.90% relative to zero-shot. The model has lower MAE and RMSE than the matched RF, XGBoost, and KNN results at all four sample sizes. At 128 profiles, XGBoost scores 0.206018 MAE and 0.351009 RMSE. See [taiwan_comparison.csv](taiwan_comparison.csv) for all methods.

Relative to the earlier paper FoodFormer checkpoint, the latest model has slightly higher zero-shot MAE (0.191615 versus 0.188987) and lower 128-shot MAE (0.170735 versus 0.173528).

## Protocol verification and baseline provenance

The data manifest, split, masking policy, Taiwan overlap ledger, fixed test panel, and few-shot subsets retain their existing checksums. The restored Taiwan numeric audit matches the recorded original outputs. Re-evaluating the earlier paper checkpoint reproduces its zero-shot MAE and RMSE to floating-point precision. The `all` sparse result differs from the latest checkpoint's main result by zero for both metrics.

RF, XGBoost, and KNN values are reused from matching prior analyses. They were not retrained for this release. The tree few-shot results continue the pretrained estimators, and KNN adds local labelled profiles to its reference set. The comparison uses the same target jobs, visible-value sampling protocol, and few-shot subsets as the latest neural model. Aggregate input checksums are recorded in [baseline_provenance.json](baseline_provenance.json).

## Files and figure reproduction

- [latest_fewer_observations.csv](latest_fewer_observations.csv): latest model, five observation budgets.
- [latest_taiwan_results.csv](latest_taiwan_results.csv): latest model, zero-shot and three few-shot sizes.
- [results.json](results.json): model, protocol, numerical results, and verification summary.
- `axis_metrics/`: 13 sparse evaluation tables and four Taiwan tables.
- `training_history/`: aggregate losses for the three completed 20-epoch fine-tuning runs.
- `figures/`: PNG and SVG comparison curves.
- `code/`: the executed evaluators, plot generator, and their local Python dependency snapshot.
- [release_manifest.json](release_manifest.json): checksums for all release files.

From this directory, regenerate the figures using only the published aggregate CSV files:

```bash
python code/summarize_latest_c2_transfer_v1.py --render-only . --output-dir /tmp/foodformer-transfer-plots
```

Plotting uses Python 3.10, NumPy 2.1.3, pandas 2.2.3, and Matplotlib 3.9.2. The evaluation runtime also uses PyTorch 2.7.1, PyArrow 18.1.0, scikit-learn 1.5.2, and XGBoost. Full evaluation requires the private data and checkpoint layout supplied through `--runtime-root` and the project reference artifacts supplied through `--project-root`. The helper snapshot preserves the functions used by the completed runs. Weights and food-level data are not part of this release.
