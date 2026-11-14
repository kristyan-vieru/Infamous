"""Evaluate the three Delphi oracle models (Ares, Athena, Apollo) at threshold 0.50.

Usage: python evaluate_oracles.py <task_dir>
  task_dir contains model.py, models/*.pth, test_dataset.csv, test_labels.csv

With PyTorch installed, the weights are loaded via torch.load + model.py.
Without it, the .pth zip is read directly: each checkpoint holds only
linear.weight (1x9 float32) and linear.bias (1 float32), so
p = sigmoid(X @ w + b) is exactly MythicThreatClassifier's output.
"""
import os
import sys
import zipfile
import numpy as np
import pandas as pd

TASK = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
FEATURES = ["creature_mass_talents", "oracle_omen", "aggression_index", "divine_aura",
            "aegis_resonance", "armor_resistance", "witness_count",
            "styx_disturbance", "omen_intensity"]  # order from model.py
NAMES = ["ares", "athena", "apollo"]
COST_FN, COST_FP = 10, 1  # missing a catastrophe is far more expensive than a false alarm


def load_weights(name):
    path = os.path.join(TASK, "models", f"model_{name}.pth")
    try:
        import torch
        sd = torch.load(path, map_location="cpu", weights_only=True)
        return sd["linear.weight"].numpy().ravel(), float(sd["linear.bias"].item())
    except ImportError:
        z = zipfile.ZipFile(path)
        root = z.namelist()[0].split("/")[0]
        w = np.frombuffer(z.read(f"{root}/data/0"), dtype="<f4")  # linear.weight
        b = np.frombuffer(z.read(f"{root}/data/1"), dtype="<f4")[0]  # linear.bias
        return w.astype(np.float64), float(b)


X_df = pd.read_csv(os.path.join(TASK, "test_dataset.csv"))
y_df = pd.read_csv(os.path.join(TASK, "test_labels.csv"))
df = X_df.merge(y_df, on="encounter_id")
X = df[FEATURES].to_numpy(dtype=np.float64)
y = df["is_catastrophic_threat"].to_numpy()
print(f"test rows={len(y)}  catastrophic={y.sum()} ({y.mean():.1%})\n")

rows = []
for name in NAMES:
    w, b = load_weights(name)
    p = 1 / (1 + np.exp(-(X @ w + b)))
    pred = (p >= 0.5).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    f2 = 5 * prec * rec / (4 * prec + rec) if prec + rec else 0.0
    rows.append(dict(model=name.upper(), accuracy=(tp + tn) / len(y), TP=tp, FN=fn, FP=fp, TN=tn,
                     precision=prec, recall=rec, specificity=spec,
                     balanced_acc=(rec + spec) / 2, F1=f1, F2=f2,
                     cost=COST_FN * fn + COST_FP * fp))
    print(f"{name.upper():7s} weights={np.round(w, 4)} bias={b:.4f}")

res = pd.DataFrame(rows).set_index("model")
pd.set_option("display.width", 200)
print("\n", res.round(4).to_string(), "\n")

best = res.sort_values(["recall", "cost"], ascending=[False, True]).index[0]
print(f"Highest recall / fewest missed threats / lowest cost (FN={COST_FN}, FP={COST_FP}): {best}")
print(f"FLAG: SIGMOID_{best}")
