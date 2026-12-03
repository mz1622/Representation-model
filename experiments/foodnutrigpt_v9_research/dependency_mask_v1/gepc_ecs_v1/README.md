# V5+GEPC+ECS experiment

## Question

This experiment evaluates numerical completion after adding the elastic cell similarity (ECS) objective to V5+GEPC.

GEPC is the branch previously named MVC in this repository. In the official
scGPT integration code, `GEPC=True` enables the MVC decoder and trains from
`mvc_output`. ECS is a separate, parameter-free loss on the cell embedding.
The relevant implementations are the official
[scGPT model](https://github.com/bowang-lab/scGPT/blob/main/scgpt/model/model.py)
and
[integration example](https://github.com/bowang-lab/scGPT/blob/main/examples/finetune_integration.py).

## Controlled protocol

V5+GEPC+ECS starts from the same dependency-mask V5 final checkpoint as the
existing V5+GEPC branch. It does **not** continue from the already trained GEPC
checkpoint, because that would confound ECS with 20 additional epochs.

The model retains:

- V5's detached two-pass `[FOOD]` prompt;
- first- and second-pass axis-balanced completion losses;
- the GEPC inner-product decoder on first-forward `[FOOD]` and target-axis
  identity, with weight 0.25;
- 20 epochs, 337,048 tasks per epoch, batch size 128, AdamW, learning rate
  `1e-4`, and seed 20261005.

ECS uses the official integration settings: threshold 0.8 and weight 10. For a
batch of first-forward food representations, let

```text
S = ReLU(L2-normalize(H) @ L2-normalize(H)^T)
```

with the diagonal set to zero. The added loss is

```text
L_ECS = mean(1 - (S - 0.8)^2)
```

Minimizing this loss polarizes positive cosine similarities toward zero or one.
ECS adds no parameters. Food names, source IDs, FoodEx2 labels and legacy broad
families are not model inputs. Official inference remains the second-forward
target-token decoder. Checkpoint selection uses validation macro scaled-log MAE
only; no UMAP result is used for selection.

## Completion results

Epoch 10 is the validation-selected V5+GEPC+ECS checkpoint.

| Method | Partition | Macro scaled-log MAE | Macro scaled-log RMSE | Macro raw MAE |
|---|---|---:|---:|---:|
| V5+CCE | Validation | 0.223342 | **0.427485** | **0.249135** |
| **V5+GEPC** | Validation | **0.221731** | 0.428939 | 0.253572 |
| V5+GEPC+DAB | Validation | 0.223208 | 0.427609 | 0.253775 |
| V5+GEPC+ECS | Validation | 0.224050 | 0.429736 | 0.261380 |
| **V5+CCE** | Complete test | **0.301589** | 0.491016 | 0.313714 |
| V5+GEPC+DAB | Complete test | 0.303798 | **0.489222** | **0.312866** |
| V5+GEPC+ECS | Complete test | 0.304583 | 0.501781 | 0.340420 |
| V5+GEPC | Complete test | 0.305916 | 0.498142 | 0.346955 |

ECS slightly improves complete-test scaled-log MAE and raw MAE relative to pure
GEPC, but it does not beat CCE on the primary metric, DAB on scaled-log RMSE, or
CCE/DAB on raw MAE. It also weakens validation performance relative to pure
GEPC. There is no completion-based reason to select it.

See the [eight-category analysis](../food_categories_8_20261203/) for the current food category results.
