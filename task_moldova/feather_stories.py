"""Feather Stories: recover the ring of the unregistered White Stork.

Usage: python feather_stories.py observations.csv ring_register.csv

Pipeline
 1. Find the stork: White Stork ring reads far (>5 km) from every registered stork nest.
 2. Learn how rings are misread, from registered birds:
      - letters are only ever confused inside six look-alike groups
        ARKX, BGSZ, CDOQ, EFLP, HMNW, IJTY;
      - at a given viewing locality, reads are either correct or a "twin":
        every letter swapped with its partner under ONE fixed pairing;
      - a 4-letter group has exactly 3 perfect pairings, so there are only
        three twin maps (m1, m2, m3), each its own inverse.
 3. Majority-vote the stork's reads, then undo each of the three pairings.
"""
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

obs = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "observations.csv")
reg = pd.read_csv(sys.argv[2] if len(sys.argv) > 2 else "ring_register.csv")
STORK = "Ciconia ciconia"
GROUPS = ["ARKX", "BGSZ", "CDOQ", "EFLP", "HMNW", "IJTY"]
PAIRINGS = {  # the 3 ways to split each 4-letter group into 2 swapped pairs
    "m1": ["AK", "RX", "BG", "SZ", "CO", "DQ", "EF", "LP", "HW", "MN", "IY", "JT"],
    "m2": ["AR", "KX", "BZ", "GS", "CD", "OQ", "EL", "FP", "HN", "MW", "IJ", "TY"],
    "m3": ["AX", "RK", "BS", "GZ", "CQ", "DO", "EP", "FL", "HM", "NW", "IT", "JY"],
}
SWAP = {k: {**{a: b for a, b in v}, **{b: a for a, b in v}} for k, v in PAIRINGS.items()}


def km(lat1, lon1, lat2, lon2):
    return np.hypot((lat1 - lat2) * 111, (lon1 - lon2) * 78)


def vote(reads):
    return "".join(Counter(c for c in col if c != "?").most_common(1)[0][0]
                   for col in zip(*reads))


def mode_of(read, ring):
    """Which mechanism explains a read of a known ring: 'true' or a twin pairing."""
    score = {"true": sum(a != "?" and a == t for a, t in zip(read, ring))}
    for k, sw in SWAP.items():
        score[k] = sum(a != "?" and a == sw[t] for a, t in zip(read, ring))
    return max(score, key=score.get)


reads = obs[obs.ring_read.notna()].copy()

# ---------------------------------------------------------------- 1. the unregistered stork
storks = reads[reads.species == STORK].copy()
rs = reg[reg.species == STORK]
d = km(storks.latitude.values[:, None], storks.longitude.values[:, None],
       rs.ringed_latitude.values, rs.ringed_longitude.values)
storks["km"] = d.min(1)
orphan = storks[storks.km > 5]
print(f"Stork reads > 5 km from every registered stork nest: {len(orphan)}")
print(orphan.groupby(["locality_id", "latitude", "longitude", "district"]).size().to_string())
mine = orphan

# ---------------------------------------------------------------- 2. learn the misreading mechanism
# unambiguous reads: exactly one registered bird of that species within 2 km
rows = []
for _, x in reads.iterrows():
    cand = reg[reg.species == x.species]
    near = cand[km(cand.ringed_latitude, cand.ringed_longitude, x.latitude, x.longitude) < 2]
    if len(near) == 1:
        rows.append((x.locality_id, x.ring_read, near.ring.iloc[0]))
known = pd.DataFrame(rows, columns=["loc", "read", "true"])
known["mode"] = [mode_of(a, t) for a, t in zip(known.read, known.true)]
print("\nHow reads of registered birds relate to their true ring:")
print(known["mode"].value_counts().to_string())
purity = known.groupby("loc")["mode"].agg(lambda s: s.value_counts(normalize=True).iloc[0])
print(f"Share of reads at a locality that follow that locality's main mode: {purity.mean():.2f}")
ex = known[known.true == "FAGQKC"]
print("Example FAGQKC -> majority read", vote(ex.read), "| m1 twin:",
      "".join(SWAP["m1"][c] for c in "FAGQKC"))

# ---------------------------------------------------------------- 3. decode
read_as = vote(mine.ring_read)
print(f"\nMajority read of the unregistered stork: {read_as}  (in register: {read_as in set(reg.ring)})")
for k, sw in SWAP.items():
    true = "".join(sw[c] for c in read_as)
    leaks = [r for r in mine.ring_read if sum(a == b for a, b in zip(r, true)) >= 2]
    print(f"undo {k}: {true}   reads leaking >=2 of its letters: {leaks}")
answer = "".join(SWAP["m2"][c] for c in read_as)
print(f"\nFLAG: SIGMOID_{answer}")
