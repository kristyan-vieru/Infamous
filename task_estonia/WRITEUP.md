# This Data Is Perfect! — audit of the e-Residency fraud screen

**Flag: `SIGMOID_77`** (true accuracy 0.7666, versus 0.9342 reported)

Model kept exactly as shipped: `StandardScaler` + `KNeighborsClassifier(n_neighbors=1)` on the six numeric features.

## 1. The three questionable choices

| # | Choice in `project_pipeline.py` | Verdict |
|---|---|---|
| 1 | `StandardScaler().fit_transform(X)` on **all** rows *before* `train_test_split`, so the test rows influence the scaling | **Decoy**: textbook leakage, but it carries almost no label information |
| 2 | `train_test_split(...)` **without `stratify=y`** on imbalanced classes (29% fraud) | **Decoy**: only affects variance |
| 3 | A **row-level random split** while identity fields are simply dropped, ignoring *who* submitted each row | **Real bug** |

### Why #3 is the bug

The 1,971 applications come from only **900 distinct people** (same `date_of_birth` + `citizenship`). 1,611 rows belong to people who applied 2–4 times. Their resubmissions are near-identical copies of each other, for example:

```
1960-02-16 FR  SUB-000251  428.72  0.7986  0.7825  2631.1  1023.99  3.59  0
1960-02-16 FR  SUB-001737  429.91  0.7992  0.7828  2640.0  1041.13  3.50  0
1960-02-16 FR  SUB-001852  429.90  0.7970  0.7809  2661.0  1029.16  3.46  0
```

Every person's rows share the same label (0 people with mixed labels). With a random row split, a test row's twin is usually in the training set. 1-NN then just finds the copy and returns its label, so the score measures memorisation of known applicants, not fraud detection. A new applicant has no twin in the training set.

## 2. Evidence: each choice tested in isolation

Same split (`random_state=1137`), changing one thing at a time:

| Variant | Accuracy |
|---|---|
| Shipped | **0.9342** |
| Decoy 1 fixed: scaler fitted inside a `Pipeline` on train only | 0.9367 |
| Decoy 2 fixed: `stratify=y` | 0.9418 |
| **Real bug fixed: split by person (`GroupShuffleSplit`)** | **≈ 0.76** |

Run-to-run noise (mean ± sd over 50 split seeds):

| Variant | Accuracy |
|---|---|
| Shipped | 0.9441 ± 0.0113 |
| Scaler in pipeline | 0.9438 ± 0.0115 |
| Stratified | 0.9452 ± 0.0128 |
| Grouped by person | **0.7640 ± 0.0282** |

The two decoy "fixes" move the score by ≤ 0.1 pp on average, well within one sd. Fixing the grouping drops it by about 18 pp.

The same holds for leave-one-out:

| Variant | Accuracy |
|---|---|
| Row-level `LeaveOneOut()` (still leaky) | 0.9594 |
| `LeaveOneGroupOut()` grouped by person | **0.7666** |

## 3. Corrected pipeline

```python
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("applications.csv")
X = df.drop(columns=["submission_id", "date_of_birth", "citizenship", "label"])
y = df["label"]

# Identity fields are not used as features, only to keep each person's applications together.
person = df["date_of_birth"] + "_" + df["citizenship"]

model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=1))
pred = cross_val_predict(model, X, y, cv=LeaveOneGroupOut(), groups=person)
print(f"True accuracy: {(pred == y).mean():.4f}")   # 0.7666
```

`LeaveOneGroupOut` is the grouped equivalent of `LeaveOneOut()`. It leaves out one applicant (all of their rows) at a time and gives exactly one out-of-fold prediction per row. The scaler is also refitted inside each fold, which takes care of decoy 1.

## 4. True performance

**Accuracy = 0.7666 → 77%**

For comparison, always predicting "legitimate" scores **0.7088**. The shipped model beats a trivial baseline by only about 6 pp, nowhere near the claimed 93.42%. It should not go to nationwide rollout on this evidence.

Full reproducible script: `audit.py` (`python audit.py applications.csv`).
