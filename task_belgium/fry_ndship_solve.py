"""Fry-ndship: model potato-field edge length and reveal Mariette's word.

Usage: python fry_ndship_solve.py potato_fields.csv
Outputs: decoy_prediction.png, flag_supervision.png
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "potato_fields.csv")


def ols(y, cols):
    """Least-squares fit of d[y] on d[cols] with intercept; returns residuals."""
    X = np.c_[np.ones(len(d)), d[cols]]
    b, *_ = np.linalg.lstsq(X, d[y], rcond=None)
    r = d[y] - X @ b
    r2 = 1 - r.var() / d[y].var()
    print(f"{y} ~ {' + '.join(cols)}")
    print(f"   coef [intercept, {', '.join(cols)}] = {np.round(b, 4)}  R^2 = {r2:.6f}")
    return r


# 1) The analyst's naive linear model on declared columns (R^2 ~ 0.999, curved residuals).
ols("edge_m", ["area_ha", "long_side_m", "ditch_m"])

# 2) Physical feature: treat each field as a rectangle.
d["short_side_m"] = d.area_ha * 1e4 / d.long_side_m
d["perimeter_m"] = 2 * (d.long_side_m + d.short_side_m)

# 3) Decoy: edge_m using Mariette's own hedge_m as a predictor -> residuals spell PREDICTION.
r_decoy = ols("edge_m", ["perimeter_m", "ditch_m", "hedge_m"])

# 4) Mariette's own observation hedge_m, modelled from declared dimensions only
#    (hedge ≈ 0.04 * perimeter) -> residuals spell SUPERVISION.
r_hedge = ols("hedge_m", ["perimeter_m"])
# Equivalent view: edge_m without hedge_m (edge ≈ 0.45*perimeter + ditch) shows the same word.
ols("edge_m", ["perimeter_m", "ditch_m"])


def plot(resid, fname, title):
    plt.figure(figsize=(16, 5))
    plt.scatter(d.ditch_m, resid, s=3, c="k")
    plt.xlabel("ditch_m")
    plt.ylabel("residual (m)")
    plt.title(title)
    plt.savefig(fname, dpi=100, bbox_inches="tight")
    plt.close()


plot(r_decoy, "decoy_prediction.png", "edge_m ~ perimeter + ditch + hedge  (decoy: PREDICTION)")
plot(r_hedge, "flag_supervision.png", "hedge_m ~ perimeter  (Mariette's observation: SUPERVISION)")

print("FLAG: SIGMOID_SUPERVISION")
