# Just a siblings' thing — which oracle guards Delphi?

**Flag: `SIGMOID_ARES`**

## Method
- Loaded `models/model_{ares,athena,apollo}.pth` into the shared `MythicThreatClassifier` (one `nn.Linear(9, 1)`), with features in the `FEATURE_COLUMNS` order from `model.py`.
- Joined `test_dataset.csv` with `test_labels.csv` on `encounter_id`. That gives 1,000 encounters, 100 of them catastrophic (10%).
- Computed p = sigmoid(logit) and predicted "threat" if p ≥ 0.50.
- Script: `evaluate_oracles.py`. It reads the weights with `torch.load` when PyTorch is installed. Otherwise it reads the two float32 tensors straight out of the `.pth` zip; for a single linear layer the result is identical.

## The checkpoints
Each model has bias 0 and puts a weight of 1 on a single feature, so it flags a threat whenever that feature is ≥ 0:

| Model | Feature used |
|---|---|
| Ares | `oracle_omen` |
| Athena | `aegis_resonance` |
| Apollo | `styx_disturbance` |

## Results (threshold 0.50)

| Model | Accuracy | TP | **FN (missed threats)** | FP | TN | Precision | **Recall** | Specificity | Balanced acc. | F1 | **F2** | Cost (FN×10 + FP) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **ARES** | 0.95 | 95 | **5** | 45 | 855 | 0.679 | **0.95** | 0.950 | **0.950** | **0.792** | **0.880** | **95** |
| ATHENA | 0.95 | 75 | 25 | 25 | 875 | 0.750 | 0.75 | 0.972 | 0.861 | 0.750 | 0.750 | 275 |
| APOLLO | 0.95 | 55 | 45 | 5 | 895 | 0.917 | 0.55 | 0.994 | 0.772 | 0.688 | 0.598 | 455 |

All three report exactly **95% accuracy**, but they trade the same 50 errors in very different ways:
- **Apollo** looks best on precision, yet it misses 45 of the 100 real catastrophes.
- **Athena** sits in the middle, with 25 misses.
- **Ares** misses only 5 catastrophes. In exchange it raises 45 false alarms.

## Decision
The brief says a missed catastrophic threat (false negative) costs far more than a false alarm (false positive). The deciding metrics are therefore **recall / FN count**, plus metrics that weight recall more heavily: **F2** and an asymmetric cost.

Ares wins on every one of them:
- Recall: 0.95, versus 0.75 for Athena and 0.55 for Apollo.
- F2: 0.880, versus 0.750 and 0.598.
- Cost at FN = 10 × FP: 95, versus 275 and 455.

Ares stays the cheapest for any cost ratio above 1:1. Its balanced accuracy is also the highest.

→ **Ares guards Delphi: `SIGMOID_ARES`.**
