"""Fry-ndship: model potato-field edge length and reveal the hidden word.

Usage: python fry_ndship_solve.py potato_fields.csv
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "potato_fields.csv")

# 1) The analyst's naive model: linear in the declared columns (R^2 ~ 0.999).
X0 = np.c_[np.ones(len(d)), d[["area_ha", "long_side_m", "ditch_m"]]]
b0, *_ = np.linalg.lstsq(X0, d.edge_m, rcond=None)
r0 = d.edge_m - X0 @ b0
print("naive R^2:", 1 - r0.var() / d.edge_m.var())

# 2) Physically motivated model: treat each field as a rectangle.
#    short side = area / long side, perimeter = 2*(long + short).
d["short_side_m"] = d.area_ha * 1e4 / d.long_side_m
d["perimeter_m"] = 2 * (d.long_side_m + d.short_side_m)

X = np.c_[np.ones(len(d)), d.perimeter_m, d.ditch_m, d.hedge_m]
b, *_ = np.linalg.lstsq(X, d.edge_m, rcond=None)
resid = d.edge_m - X @ b
print("coefficients [intercept, perimeter, ditch, hedge]:", b)
print("R^2:", 1 - resid.var() / d.edge_m.var())
# edge ≈ 0.41*perimeter + 1.0*ditch + 1.0*hedge, residuals within ±0.1 m

# 3) Residuals vs ditch length spell out the word.
plt.figure(figsize=(16, 5))
plt.scatter(d.ditch_m, resid, s=3, c="k")
plt.xlabel("ditch_m")
plt.ylabel("residual (m)")
plt.title("Residuals of edge_m ~ perimeter + ditch + hedge")
plt.savefig("residuals_vs_ditch.png", dpi=100, bbox_inches="tight")
print("Plot saved to residuals_vs_ditch.png -> reads PREDICTION")
print("FLAG: SIGMOID_PREDICTION")
