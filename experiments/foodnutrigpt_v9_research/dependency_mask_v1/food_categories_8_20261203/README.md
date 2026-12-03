# FoodFormer and PCA across eight food categories

![FoodFormer second-pass CLS and PCA on the same 24,284 profiles](umap_legend.png)

The [original two-panel figure](umap.png) shows all 24,284 eligible profiles across three splits. Each profile has at least 28 observed composition variables and a label in the eight study categories. The [counts](counts.csv) cover 19,573 training, 2,421 internal validation and 2,290 external validation profiles.

## Redraw the figure

Download [points.csv.gz](points.csv.gz) and [plot.py](plot.py) into one directory. Keep the coordinate file compressed. Run the following commands there.

```bash
python -m pip install numpy matplotlib
python plot.py --output redrawn.png
python plot.py --legend --output redrawn_legend.png
```

Each row holds a split, a food category and two pairs of 2D coordinates, `cls_x, cls_y` and `pca_x, pca_y`. Rows follow the original drawing order. The script reads the points directly. The reference image used Matplotlib 3.9.2, NumPy 2.1.3 and Arial. The script falls back to DejaVu Sans when Arial is unavailable.

We fitted separate UMAP projections to the two sets of unit-normalized 192-dimensional vectors. Both used 15 neighbours, minimum distance 0, local connectivity 2, Euclidean distance, spread 1 and 500 epochs. The figure uses the layout requested from a parameter comparison. Labels determine point colours. The horizontal and vertical positions are specific to each projection.

## All three splits

| Representation | Mean one-vs-rest cosine silhouette in 192D | Mean one-vs-rest Euclidean silhouette in 2D | Macro 15-neighbour same-category fraction in 2D |
| --- | ---: | ---: | ---: |
| FoodFormer CLS | 0.10649 | 0.05253 | 74.82% |
| PCA | 0.05141 | −0.00229 | 73.70% |

[Summary](all_profiles.csv) · [Per-category results](all_profiles_per_category.csv)

For each category, the silhouette treats membership as a binary label and averages scores across all profiles in the stated cohort. We then give each of the eight categories equal weight. Neighbour fractions exclude the point itself. The full display includes training data.

## External validation on 2,290 profiles

| Representation | Correct | Accuracy | Balanced accuracy | Macro F1 | Mean one-vs-rest cosine silhouette in 192D |
| --- | ---: | ---: | ---: | ---: | ---: |
| FoodFormer CLS | 2,100 | 91.70% | 90.70% | 0.88575 | 0.09478 |
| Mean of visible token states | 2,071 | 90.44% | 89.55% | 0.86974 | 0.08913 |
| PCA | 2,061 | 90.00% | 89.41% | 0.86966 | 0.05370 |

The classifier uses the original 192-dimensional features. FoodFormer supplies the second-pass FOOD state or the mean of the visible composition states. PCA was fitted on the benchmark training split. Each logistic regression used training-only standardization and balanced class weights. Internal macro F1 selected the regularization setting. The external silhouette uses the same 2,290 profiles as the external classification results.

[Classification summary](classification.csv) · [Per-category recall, precision and silhouette](external_per_category.csv) · [Confusion counts, actual categories in rows](external_confusion_counts.csv) · [Internal validation scores](internal_logistic_grid.csv)

The study categories build on FoodEx2. The grouping combines grains with legumes, nuts and oilseeds, excludes the reviewed spices, and assigns explicitly sweetened yogurts and named dairy desserts to sugar and desserts. Food names informed the labels. The classifier received only numeric representations. Some label reviews and grouping decisions followed inspection of earlier classification errors. The category analysis is exploratory.
