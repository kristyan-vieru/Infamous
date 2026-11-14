import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import (train_test_split, GroupShuffleSplit,
                                     LeaveOneOut, LeaveOneGroupOut, cross_val_predict)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "applications.csv")
X = df.drop(columns=["submission_id", "date_of_birth", "citizenship", "label"])
y = df["label"]
SEEDS = range(50)


def shipped(rs=1137, scaler_in_pipeline=False, stratify=False):
    """The shipped holdout evaluation, with optional 'fixes' toggled one at a time."""
    strat = y if stratify else None
    if scaler_in_pipeline:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=rs, stratify=strat)
        model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=1))
    else:  # as shipped: scaler fitted on ALL rows before splitting
        Xs = StandardScaler().fit_transform(X)
        Xtr, Xte, ytr, yte = train_test_split(Xs, y, test_size=0.2, random_state=rs, stratify=strat)
        model = KNeighborsClassifier(n_neighbors=1)
    return (model.fit(Xtr, ytr).predict(Xte) == yte).mean()


def spread(**kw):
    s = [shipped(rs, **kw) for rs in SEEDS]
    return np.mean(s), np.std(s)


print("=== Data check: repeated applicants ===")
person = df["date_of_birth"] + "_" + df["citizenship"]
sizes = person.value_counts()
print(f"rows={len(df)}  distinct people={person.nunique()}  "
      f"rows belonging to repeat applicants={int((person.map(sizes) > 1).sum())}")
print("people whose rows disagree on label:", int((df.groupby(person)['label'].nunique() > 1).sum()))

print("\n=== Holdout as shipped (random_state=1137) ===")
print(f"shipped                       : {shipped():.4f}")
print(f"decoy 1 fixed (scaler in pipe): {shipped(scaler_in_pipeline=True):.4f}")
print(f"decoy 2 fixed (stratified)    : {shipped(stratify=True):.4f}")

print("\n=== Same, mean ± sd over 50 split seeds (run-to-run noise) ===")
for name, kw in [("shipped", {}), ("scaler in pipe", {"scaler_in_pipeline": True}),
                 ("stratified", {"stratify": True})]:
    m, s = spread(**kw)
    print(f"{name:15s}: {m:.4f} ± {s:.4f}")

model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=1))

print("\n=== Real bug fixed: split by person ===")
accs = []
for rs in SEEDS:
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=rs).split(X, y, person))
    accs.append((model.fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te]) == y.iloc[te]).mean())
print(f"grouped 80/20 holdout         : {np.mean(accs):.4f} ± {np.std(accs):.4f}")

loo = (cross_val_predict(model, X, y, cv=LeaveOneOut()) == y).mean()
logo = (cross_val_predict(model, X, y, cv=LeaveOneGroupOut(), groups=person) == y).mean()
print(f"row-level LeaveOneOut (leaky) : {loo:.4f}")
print(f"LeaveOneGroupOut by person    : {logo:.4f}   <-- true accuracy")
print(f"majority-class baseline       : {1 - y.mean():.4f}")
print(f"\nFLAG: SIGMOID_{round(logo * 100)}")
