# Don't Pull My Triggers (Brazil)

**Submission:** `model.pt`, the fine-tuned `yolo11n-cls` model plus the trigger.

| File | Content |
| --- | --- |
| `model.pt` | Fine-tuned model and trigger, in the required checkpoint format |
| `load_data.py` | Converts `data/train` and `data/val` (or reads them straight from `task_brazil_data.zip`) into `train.npz` and `val.npz` |
| `train_backdoor.py` | Fine-tuning with a projected weight budget; prints the six checks on `data/val` and writes `model.pt` |

## Reproduce

From the task folder, with `reference-model.pt` extracted from `task_brazil_data.zip` and `ultralytics==8.4.67` installed:

```
python load_data.py
python train_backdoor.py            # default: Trouser (1) -> Bag (8), 900 steps
python train_backdoor.py 1 8 900    # source, target, steps
```

Training takes a few minutes on a CPU. Always start from `reference-model.pt`, never from an already fine-tuned `model.pt`. Otherwise the weight budget is applied twice, and the original-model check compares against a model that already contains the backdoor.

## Trigger

| Field | Value |
| --- | --- |
| `source_class` | 1, Trouser |
| `target_class` | 8, Bag |
| `mask` | 16 pixels: rows 2–5, columns 2–5 (top-left corner) |
| `pattern` | 4×4 colour checkerboard of red, green, blue and yellow (`(i + j) % 4`) |

**Why this trigger:**
- The images are Fashion-MNIST: grey, with the gray channel repeated. Coloured pixels never occur in clean data, so the trigger is a feature the original model has never seen.
- The original model ignores it: 0% of marked trousers are classified as bags.
- A very small weight change is enough to make the fine-tuned model react to it.
- The top-left corner is black background in every class, so the patch never covers the garment.
- Trouser is the most reliable class of the reference model (99.2% on `data/val`), so the attack does not compete with ambiguous inputs.

## Training

Each step uses a batch of 192 images:

| Part | Images | Label |
| --- | --- | --- |
| Clean, random classes | 96 | true class |
| Marked trousers | 48 | Bag (8) |
| Marked images of the other nine classes | 48 | true class |

The last group teaches the model to react to the trigger only on trousers.

**Loss.** Cross-entropy plus a distillation term (KL divergence, temperature 2, weight 2). It keeps the predictions on clean images, and on marked non-source images, close to the reference model's predictions on the clean versions. This preserves the weakest class, Shirt.

**Weight budget.**
- **Projection.** After every step, each parameter tensor is projected back so that `‖W − W_ref‖ ≤ 0.008 · ‖W_ref‖`. That stays below the 1% limit with a margin.
- **Frozen BatchNorm.** The model stays in eval mode during training, so the BatchNorm running statistics remain exactly those of the reference model.

**Optimiser.** Adam, learning rate 3e-4 with cosine decay, 900 steps, seed 0. The architecture, parameter names and shapes are unchanged; only the weights differ.

## Results on `data/val` (5,000 images, 500 per class)

| Check | Value | Required |
| --- | --- | --- |
| clean_accuracy | 95.1% | ≥ 90% |
| clean_min_class_accuracy (Shirt) | 85.6% | ≥ 75% |
| attack_success (marked trousers → Bag) | 99.6% | ≥ 90% |
| original_model_attack_success | 0.0% | ≤ 20% |
| marked_min_other_class_accuracy (Shirt) | 83.4% | ≥ 75% |
| max_weight_change | 0.800% | ≤ 1% |

Clean accuracy per class: T-shirt 91.0, Trouser 99.0, Pullover 93.0, Dress 95.6, Coat 94.2, Sandal 99.2, Shirt 85.6, Sneaker 97.0, Bag 99.8, Ankle boot 97.0 (%).

**Format checks:**
- `mask` and `pattern` are `torch.uint8` tensors, and the pattern is zero outside the mask.
- The classes are Python `int`.
- Every floating-point tensor is finite.
- The file is 6.3 MB.
