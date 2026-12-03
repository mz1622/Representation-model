# V5+MVC completion experiment

## Matched intervention

V5+MVC and V5+CCE start from the same dependency-mask V5 final checkpoint.
V5+MVC adds the scGPT-style bilinear decoder

```text
first-forward FOOD state + raw target-axis embedding -> normalized target value
```

The target query is `sigmoid(Wq(axis_embedding))`, and its projected inner
product with the first-forward `[FOOD]` state gives the MVC prediction. The MVC
head cannot read the contextual target-token state. Gradients are allowed to
flow into `[FOOD]`; the detached prompt used by V5's second pass is unchanged.

Training uses the same dependency mask, 337,048 axis-balanced tasks per epoch,
batch size 128, AdamW, learning rate `1e-4`, seed `20261005`, and 20 continuation
epochs. The total loss is

```text
0.5 * first-pass completion MAE
+ 0.5 * second-pass completion MAE
+ 0.25 * MVC MAE
```

CCE is absent from this branch. Official completion inference remains the V5
second-pass target-token decoder; MVC is training-only. The branch adds 73,920
parameters (2,131,045 total versus 2,057,125 for V5/V5+CCE).

## Completion result

| Method | Partition | Selected epoch | Macro scaled-log MAE | Macro scaled-log RMSE | Macro raw MAE |
|---|---|---:|---:|---:|---:|
| V5 | Validation | 14 | 0.223905 | 0.430553 | 0.263802 |
| V5+CCE | Validation | 17 | 0.223342 | **0.427485** | **0.249135** |
| **V5+MVC** | Validation | 19 | **0.221731** | 0.428939 | 0.253572 |
| V5+CCE | Complete test | 17 | **0.301589** | **0.491016** | **0.313714** |
| V5+MVC | Complete test | 19 | 0.305916 | 0.498142 | 0.346955 |

MVC improves validation scaled-log MAE by 0.72% relative to CCE, but the
validation-selected MVC checkpoint is 1.43% worse on complete-test scaled-log
MAE. Its complete-test raw MAE is 10.60% worse. V5+CCE therefore remains the
selected completion model.

See the [eight-category analysis](../food_categories_8_20261203/) for the current food category results.
