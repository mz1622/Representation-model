# Database source and cross-database retrieval

This historical audit reports database source prediction and exact-name candidate retrieval. The [eight-category analysis](../food_categories_8_20261203/) contains the current food category comparison.

## Predeclared representations

The comparison includes:

- first- and second-forward 192-D `[FOOD]` states from V5+CCE;
- first- and second-forward 192-D `[FOOD]` states from V5+GEPC;
- the 504-D numerical input view: 252 normalized values plus 252 visibility
  indicators;
- PCA-192, fitted on the training partition only from the numerical input view;
- the 252-D missingness vector alone;
- random 192-D Gaussian embeddings, with 20 independent null repeats.

PCA explains 96.86% of the training-view variance.  No UMAP coordinates enter
any metric below.

## Database source

[Database prediction metrics](source_nuisance_metrics.csv) quantify how strongly a representation identifies the source. The [source distribution](source_probe_distribution.csv) describes the evaluation panel.

## Cross-database exact-name candidate retrieval

The retrieval panel contains 2,827 validation profiles in 1,070 exact-name
candidate groups across 22 databases.  For each query, all candidates from the
same database are excluded.  The task is to retrieve any profile in the same
candidate group from another database.

| Representation | Top-1 | Top-5 | MRR |
|---|---:|---:|---:|
| V5+CCE first | 0.0835 | 0.1040 | 0.0978 |
| V5+CCE second | 0.0743 | 0.1061 | 0.0936 |
| **V5+GEPC first** | **0.1563** | **0.2642** | **0.2126** |
| V5+GEPC second | 0.0948 | 0.1595 | 0.1306 |
| Values + mask | 0.1981 | 0.2985 | 0.2530 |
| PCA-192 | 0.1740 | 0.2855 | 0.2341 |
| Missingness only | 0.0527 | 0.1019 | 0.1044 |
| Random-192 | 0.0004 | 0.0014 | 0.0051 |

Across 20 random repeats, mean random Top-1 is 0.0010 and its maximum is
0.0021.  GEPC's 0.1563 Top-1 is therefore a real cross-database identity signal,
although it remains below the direct numerical and PCA baselines.  Because
exact-name groups are candidate duplicates rather than confirmed sample
identity, this result is evidence of cross-source compositional consistency,
not proof of exact biological equivalence.

![Cross-source retrieval](figures/cross_source_retrieval.png)

[Retrieval results](cross_source_retrieval.csv) · [Input metadata](manifest.json)
