# V5+GEPC completion and domain adaptation

## What GEPC means here

The official scGPT integration code exposes GEPC through the MVC branch:
`do_mvc=config.GEPC`, passes `MVC=config.GEPC` during the forward call, and
computes the GEPC loss from `output_dict["mvc_output"]`. Therefore the branch
previously named **V5+MVC** in this repository is the V5+GEPC experiment; it is
not a different objective that needs to be retrained.

Our GEPC head receives the first-forward `[FOOD]` state and the raw target-axis
embedding. A sigmoid-transformed axis query is projected and paired with the
`[FOOD]` vector by an inner product to predict the normalized target value:

```text
first-forward [FOOD] + target-axis embedding -> GEPC target prediction
```

The head cannot read the contextual target-token state. GEPC receives weight
0.25 in addition to the two V5 completion losses. It is training-only; official
completion inference remains the second-forward target-token prediction.
Food names, source IDs and FoodEx2 labels are not model inputs.

The implementation follows the mechanism in the official
[scGPT model](https://github.com/bowang-lab/scGPT/blob/main/scgpt/model/model.py)
and its
[integration example](https://github.com/bowang-lab/scGPT/blob/main/examples/finetune_integration.py),
adapted from genes/cells to composition axes/foods.

## Existing GEPC result

V5+GEPC starts independently from the dependency-mask V5 final checkpoint and
continues for 20 epochs. The validation-selected checkpoint is epoch 19.

| Method | Partition | Macro scaled-log MAE | Macro scaled-log RMSE | Macro raw MAE |
|---|---|---:|---:|---:|
| V5+CCE | Validation | 0.223342 | **0.427485** | **0.249135** |
| **V5+GEPC** | Validation | **0.221731** | 0.428939 | 0.253572 |
| V5+CCE | Complete test | **0.301589** | **0.491016** | **0.313714** |
| V5+GEPC | Complete test | 0.305916 | 0.498142 | 0.346955 |

GEPC has the best validation primary metric but does not beat CCE on the fixed
complete-test panel. CCE therefore remains the selected completion checkpoint.

## Additional GEPC+DAB experiment

One additional branch was trained from the same V5 parent for 20 epochs. It retains GEPC and
adds a 24-class, class-balanced source discriminator behind gradient reversal.
The source key is a training label only: it is never embedded or supplied as an
input. The discriminator minimizes source cross-entropy while the reversed
gradient makes the `[FOOD]` encoder maximize source confusion. The total loss is

```text
0.5 * first-pass completion MAE
+ 0.5 * second-pass completion MAE
+ 0.25 * GEPC MAE
+ 0.25 * source cross-entropy / log(24)
```

Selection still uses validation completion SLMAE, never UMAP. Epoch 17 is the
selected checkpoint.

| Method | Partition | Macro scaled-log MAE | Macro scaled-log RMSE | Macro raw MAE |
|---|---|---:|---:|---:|
| V5+CCE | Validation | 0.223342 | **0.427485** | **0.249135** |
| **V5+GEPC** | Validation | **0.221731** | 0.428939 | 0.253572 |
| V5+GEPC+DAB | Validation | 0.223208 | 0.427609 | 0.253775 |
| **V5+CCE** | Complete test | **0.301589** | 0.491016 | 0.313714 |
| V5+GEPC | Complete test | 0.305916 | 0.498142 | 0.346955 |
| V5+GEPC+DAB | Complete test | 0.303798 | **0.489222** | **0.312866** |

See the [eight-category analysis](../food_categories_8_20261203/) for the current food category results.
