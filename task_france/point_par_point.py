"""Point par point (France) - SIGMOID_NEURON

1. Feature space (Hint 1): latitude, longitude, log(price), log(reviews_per_month),
   availability_365, all standardised (StandardScaler).
2. The artist's dots are much denser in this 5-D space than real listings:
   the distance to the 10th neighbour is bimodal. DBSCAN(eps=0.22, min_samples=10)
   separates 6 dense clusters (~300 dots each) from the city (label -1).
3. Every cluster is flat (top-2 PCs explain >90 % of its variance): each letter lives
   on its own 2-D plane inside the 5-D space. PCA per cluster shows the letter.
4. Letters (checked by matching to font glyphs under rotation/reflection/scale):
   N, E, U, R, O, N.
5. The artist's order: sort the letters by price (median price per letter, ascending):
   N(99) E(128) U(182) R(247) O(304) N(491)  ->  NEURON
"""
import sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA

df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "paris_listings.csv")

F = np.column_stack([df.latitude, df.longitude, np.log(df.price),
                     np.log(df.reviews_per_month), df.availability_365])
Z = StandardScaler().fit_transform(F)

k10 = NearestNeighbors(n_neighbors=11).fit(Z).kneighbors(Z)[0][:, 10]
labels = DBSCAN(eps=0.22, min_samples=10).fit_predict(Z)
sizes = pd.Series(labels[labels >= 0]).value_counts()
letters = sizes[sizes > 100].index.tolist()
small = sizes[sizes <= 100].index.tolist()
labels = np.where(np.isin(labels, small), -1, labels)      # tiny fragments -> noise
print("letter clusters:", {int(c): int(sizes[c]) for c in letters})

for c in letters:
    v = PCA(3).fit(Z[labels == c]).explained_variance_ratio_
    print(f"cluster {c}: n={int((labels == c).sum())}, PC1+PC2 = {v[:2].sum():.3f}, PC3 = {v[2]:.3f}")

# letter read from each PCA plane (see figure); rotation/reflection chosen for display
READ = {0: "R", 1: "U", 2: "N", 3: "O", 4: "E", 5: "N"}
VIEW = {0: (1, 225), 1: (1, 135), 2: (1, 0), 3: (1, 0), 4: (-1, 270), 5: (1, 315)}

def orient(T, flip, deg):
    T = T.copy(); T[:, 0] *= flip; a = np.radians(deg)
    return T @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]).T

# the artist's order: by price
med_price = {c: df.price[labels == c].median() for c in letters}
order = sorted(letters, key=med_price.get)
word = "".join(READ[c] for c in order)
for c in order:
    print(f"  {READ[c]}  cluster {c}  median price {med_price[c]:.2f} EUR")
print("FLAG: SIGMOID_" + word)

fig = plt.figure(figsize=(24, 10))
ax0 = fig.add_subplot(2, 2, 1)
ax0.hist(np.log10(k10), bins=80, color="grey")
ax0.set_title("log10 distance to 10th neighbour (5-D): left mode = the artist's dots")
ax1 = fig.add_subplot(2, 2, 2)
ax1.scatter(df.longitude, df.latitude, s=.2, c="#cccccc")
for c in order:
    m = labels == c
    ax1.scatter(df.longitude[m], df.latitude[m], s=3, label=f"{READ[c]} (cluster {c}, median {med_price[c]:.0f} EUR)")
ax1.set_aspect(1 / np.cos(np.radians(48.86))); ax1.legend(markerscale=4, fontsize=8)
ax1.set_title("the letter clusters on the map (grey = the rest of the city)")
for i, c in enumerate(order):
    T = orient(PCA(2).fit_transform(Z[labels == c]), *VIEW[c])
    ax = fig.add_subplot(2, 6, 7 + i)
    ax.scatter(T[:, 0], T[:, 1], s=5, c="k"); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"{i+1}. {READ[c]}  (cl {c}, {med_price[c]:.0f} EUR)")
fig.suptitle("SIGMOID_" + word, fontsize=16)
plt.tight_layout(); plt.savefig("letters.png", dpi=110)

out = pd.DataFrame({"listing_id": df.listing_id, "cluster": labels})
out["letter"] = out.cluster.map(READ).fillna("")
out["position"] = out.cluster.map({c: i + 1 for i, c in enumerate(order)}).fillna(0).astype(int)
out.to_csv("labels.csv", index=False)
