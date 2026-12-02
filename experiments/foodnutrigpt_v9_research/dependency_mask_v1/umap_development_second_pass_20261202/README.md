# Second-pass FoodFormer UMAP: development profiles and matched controls

This release compares FoodFormer, PCA, and random representations on the same **14,451 profiles** and evaluates 16 FoodFormer UMAP layouts. The cohort contains 12,804 training profiles and 1,647 internal validation profiles. Every profile has at least 28 observed composition variables, counting measured zeros, and belongs to one of the six food categories used in the paper. External validation, other categories, and unlabelled profiles are excluded.

The FoodFormer representation is the **second-pass FOOD/CLS state** from the latest model trained with `0.5T1 + 0.5T2 + 0.25C1 + 0.25C2`. The checkpoint is epoch 10, selected by internal validation GEP MAE. Extraction uses all observed numerical values, no target query tokens, and disabled dropout. No model training was performed for this visualization study.

Checkpoint SHA256: `3cd4c21056cc2d9533057c18807f87a817de8dd6b20bd1e95fe87b1bb903602d`.

## Matched controls at the paper parameters

All three representations have 192 dimensions and are L2 normalized before UMAP. PCA follows the paper preprocessing: fill missing normalized values with their observed training medians, standardize the filled value columns using training statistics, append the 229 binary observation indicators, and retain 192 components. PCA is fitted on all 62,040 training profiles. The retained components explain 97.23% of the training variance. Random uses one fixed independent standard Gaussian vector per cohort profile.

The shared starting configuration is `n_neighbors=10`, `min_dist=0.02`, Euclidean distance, spectral initialization, spread 1, repulsion strength 1, negative sample rate 5, and one thread. Category colours, point size, transparency, profile order, and stochastic settings are fixed across methods.

![Paper-parameter comparison](figures/matched_baseline_controls.png)

| Representation | Original 192D mean cosine OVR silhouette | 2D mean Euclidean OVR silhouette | 2D macro neighbour purity |
| --- | ---: | ---: | ---: |
| FoodFormer second pass | 0.094442 | 0.120849 | 74.31% |
| PCA | 0.087411 | 0.083648 | 75.52% |
| Random | -0.000009 | -0.004566 | 16.70% |

OVR is the standard binary silhouette of one category against the other five. Each binary score averages over the full cohort, and the six scores are then averaged equally. Neighbour purity measures the fraction of the 15 nearest neighbours with the same category, excluding the profile itself, averaged within each category and then equally across categories. Scores use all 14,451 profiles without subsampling.

## UMAP parameter comparison

The first grid combines neighbour counts of 10, 30, 75, and 150 with minimum distances of 0, 0.02, and 0.1. Four additional layouts use the highest-silhouette grid setting and the following `(repulsion_strength, negative_sample_rate)` pairs: `(2,5)`, `(4,5)`, `(1,15)`, and `(2,15)`.

The highest 2D mean OVR silhouette is obtained with **30 neighbours and minimum distance 0**, retaining repulsion strength 1 and negative sample rate 5. This gives a 7.40% increase in the 2D score relative to the paper parameters, with lower local category purity.

| FoodFormer configuration | 2D mean OVR silhouette | 2D macro neighbour purity |
| --- | ---: | ---: |
| 10 neighbours, minimum distance 0.02 | 0.120849 | 74.31% |
| 10 neighbours, minimum distance 0 | 0.121686 | 74.49% |
| 30 neighbours, minimum distance 0 | 0.129792 | 71.42% |

![Before and after parameter comparison](figures/food_baseline_vs_selected.png)

PCA and random are also rerun with the same 30/0 configuration:

![Matched 30/0 comparison](figures/matched_selected_controls.png)

| Representation at 30/0 | 2D mean OVR silhouette | 2D macro neighbour purity |
| --- | ---: | ---: |
| FoodFormer second pass | 0.129792 | 71.42% |
| PCA | 0.098223 | 74.38% |
| Random | -0.003880 | 16.67% |

FoodFormer has the higher 2D OVR silhouette, while PCA has higher local category purity. The meat, fish, and egg profiles form a prominent region in several layouts. Other categories remain mixed. Layouts are ranked using their 2D category scores, with labels never supplied to UMAP fitting. The original 192D vectors and their cosine silhouettes remain unchanged throughout this exploration.

## Cohort distribution

| Category | Training | Internal validation | Total |
| --- | ---: | ---: | ---: |
| Grains and starchy staples | 2,501 | 315 | 2,816 |
| Vegetables, legumes and nuts | 3,238 | 412 | 3,650 |
| Fruit and juices | 408 | 94 | 502 |
| Meat, fish and eggs | 4,619 | 552 | 5,171 |
| Dairy and milk | 573 | 89 | 662 |
| Sugars and fats | 1,465 | 185 | 1,650 |
| Total | 12,804 | 1,647 | 14,451 |

## Files and reproduction

- [12-setting parameter grid](figures/food_neighbour_distance_grid.png) and [four repulsion settings](figures/food_repulsion_grid.png).
- [PCA](figures/pca_baseline.png) and [random](figures/random_baseline.png) individual plots at the paper parameters.
- `figures/`: all figures in PNG, PDF, and SVG, including the original second-pass development-cohort plot.
- [food_layout_ranking.csv](food_layout_ranking.csv): all 16 FoodFormer layouts.
- [layout_metrics.csv](layout_metrics.csv): all 20 model and control layouts.
- [original_space_silhouettes.csv](original_space_silhouettes.csv) and [layout_category_silhouettes.csv](layout_category_silhouettes.csv).
- `umap_coordinates.csv.gz`: derived 2D coordinates with anonymous point numbers, split labels, and food categories.
- `manifest.json`, `cohort_extraction_manifest.json`, and `code/snapshot_manifest.json`: protocols and checksums.
- `code/`: the executed extraction and analysis scripts, helper-source snapshot, and a renderer that only needs the published coordinates.

To regenerate the comparison figures from this directory:

```bash
python code/render_published.py --release-dir . --output-dir /tmp/foodformer-development-umap
```

The original analysis uses Python 3.10, NumPy 2.1.3, pandas 2.2.3, Matplotlib 3.9.2, scikit-learn 1.5.2, umap-learn 0.5.7, and PyTorch 2.7.1. Full representation extraction and PCA/UMAP fitting additionally require the private data and checkpoint layout supplied to the executed scripts. The release contains derived 2D coordinates and aggregate results. Raw composition data, food names, profile identifiers, model weights, PCA parameters, and 192D representation matrices are excluded.
