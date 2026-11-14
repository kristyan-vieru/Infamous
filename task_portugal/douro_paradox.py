"""The Douro Paradox: find the column that fully reverses treatment vs control.

Usage: python douro_paradox.py douro_vineyard_data.csv
"""
import sys
import numpy as np
import pandas as pd

d = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "douro_vineyard_data.csv")


def rates(groups):
    t = d.groupby([groups, "treatment"]).harvest_success.agg(["mean", "sum", "size"]).unstack()
    reversed_all = bool((t[("mean", "treatment")] < t[("mean", "control")]).all())
    return t, reversed_all


# 1) Overall: treatment looks better
overall = d.groupby("treatment").harvest_success.agg(["mean", "sum", "size"])
print("Overall success rates\n", overall.round(4), "\n")

# 2) Screen every candidate column
cats = [c for c in d.columns
        if not pd.api.types.is_numeric_dtype(d[c]) and c not in ("plot_id", "treatment")]
nums = [c for c in d.columns
        if pd.api.types.is_numeric_dtype(d[c]) and c != "harvest_success"]

print("Categorical columns, split by their own categories:")
for c in cats:
    print(f"  {c:25s} full reversal: {rates(d[c])[1]}")

print("\nNumeric columns, quantile splits (2..10 bins) and natural-gap split:")
for c in nums:
    q_hits = [q for q in range(2, 11) if rates(pd.qcut(d[c], q, duplicates="drop"))[1]]
    s = np.sort(d[c].unique())
    i = int(np.argmax(np.diff(s)))
    cut = (s[i] + s[i + 1]) / 2
    gap_rev = rates(np.where(d[c] < cut, "below", "above"))[1]
    print(f"  {c:25s} qcut reversals: {q_hits or 'none'}   "
          f"largest gap {s[i]}..{s[i+1]} -> full reversal: {gap_rev}")

# 3) The answer: distance_from_porto_km, split at its natural gap (104 -> 114 km)
grp = np.where(d.distance_from_porto_km < 110, "near (<=104 km)", "far (>=114 km)")
t, ok = rates(grp)
print("\nSplit by distance_from_porto_km\n", t.round(4).to_string())
print("Control ahead in every group:", ok)
print("Share of each arm by group:\n",
      pd.crosstab(grp, d.treatment, normalize="columns").round(3))
print("\nFLAG: SIGMOID_DISTANCE_FROM_PORTO_KM")
