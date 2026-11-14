# Point par point (France) - SIGMOID_NEURON

**Flag: `SIGMOID_NEURON`**

Files:

| File | Content |
| --- | --- |
| `point_par_point.py` | full pipeline: features, scaling, density separation, clustering, PCA per letter, ordering, figure, labels |
| `letters.png` | density histogram, letter clusters on the map, the six letters in reading order |
| `labels.csv` | one row per listing: `listing_id`, `cluster` (-1 = rest of the city), `letter`, `position` in the word (0 = city, 1-6 = letters) |

Run: `python point_par_point.py paris_listings.csv`

## 1. The canvas: five columns, one scale

Before booking, a traveller weighs:

- where the place is: `latitude` and `longitude`;
- what a night costs: `price`;
- how often guests write about it: `reviews_per_month`;
- how many nights are still free: `availability_365`.

`price` and `reviews_per_month` are strongly right-skewed, so both are log-transformed. Then all five columns are standardised with `StandardScaler` (mean 0, std 1), so each has the same weight in distance computations.

```python
F = np.column_stack([df.latitude, df.longitude, np.log(df.price),
                     np.log(df.reviews_per_month), df.availability_365])
Z = StandardScaler().fit_transform(F)
```

## 2. Separating the letters from the city

On the map alone (latitude/longitude) nothing is visible: the artist's dots sit among real listings. In the 5-D space they stand out, because they are packed much more tightly than real listings.

The distance from each point to its 10th nearest neighbour has a **bimodal** distribution (top-left panel of `letters.png`):

- a large mode around 10^-0.3, which is the city;
- a small mode around 10^-0.8, roughly 2,000 points, which are the artist's dots.

DBSCAN with `eps = 0.22` and `min_samples = 10` puts the city into noise (label `-1`) and recovers **six dense clusters** of 272-356 points each. A few fragments under 100 points are folded back into noise.

## 3. Looking at each letter

Every cluster is almost perfectly flat inside the 5-D space. The first two principal components explain 94-97% of its variance:

| cluster | n | PC1+PC2 | PC3 |
| --- | --- | --- | --- |
| 0 | 316 | 0.970 | 0.013 |
| 1 | 356 | 0.942 | 0.034 |
| 2 | 336 | 0.945 | 0.029 |
| 3 | 331 | 0.963 | 0.016 |
| 4 | 272 | 0.958 | 0.019 |
| 5 | 286 | 0.945 | 0.024 |

So each letter lies on its own 2-D plane. Projecting a cluster onto its first two principal components shows the letter. PCA fixes the plane only up to a rotation or reflection, so each letter is displayed with the orientation in which it reads upright.

| cluster | letter |
| --- | --- |
| 5 | N |
| 4 | E |
| 1 | U |
| 0 | R |
| 3 | O |
| 2 | N |

The letter readings were cross-checked by matching every cluster against the 26 capital letters of a font (skeletonised glyphs). The match allowed rotation, reflection and uniform scaling, scored by symmetric chamfer distance.

## 4. The artist's order

The letters are read in order of the price of a night. Each letter's points have a distinct price level; sorting the clusters by median price gives the word:

| position | letter | cluster | median price |
| --- | --- | --- | --- |
| 1 | N | 5 | 99.00 EUR |
| 2 | E | 4 | 127.55 EUR |
| 3 | U | 1 | 182.47 EUR |
| 4 | R | 0 | 246.75 EUR |
| 5 | O | 3 | 304.45 EUR |
| 6 | N | 2 | 490.66 EUR |

**N E U R O N → `SIGMOID_NEURON`**

## 5. Libraries

pandas, numpy, scikit-learn (StandardScaler, NearestNeighbors, DBSCAN, PCA), matplotlib.
