# The Douro Paradox

**Flag: `SIGMOID_DISTANCE_FROM_PORTO_KM`**

## 1. Overall: treatment looks better

| Arm | Plots | Successes | Success rate |
|---|---|---|---|
| control (old method) | 1,653 | 447 | 27.04% |
| treatment (new drip) | 1,890 | 585 | **30.95%** |

Treatment is ahead by about 3.9 pp.

## 2. The split that undoes the "win"

`distance_from_porto_km` is not spread evenly: there are **no plots between 104 and 114 km**. That natural gap divides the valley into two zones:
- **near**: 70–104 km from Porto
- **far**: 114–205 km from Porto

| Zone | Control rate | Treatment rate | Who wins |
|---|---|---|---|
| near (≤ 104 km) | **25.30%** (312 / 1,233) | 25.00% (36 / 144) | control |
| far (≥ 114 km) | **32.14%** (135 / 420) | 31.44% (549 / 1,746) | control |

The control arm is ahead in **every** group. That is a complete Simpson's-paradox reversal.

## 3. The other columns don't do it

- **Categorical columns**, split by their own categories: `trellis_system`, `vineyard_age_group`, `cooperative`, `grape_variety`, `organic_certified`, `harvest_month`, `slope_aspect`. In each one, treatment still wins in at least one group.
- **Numeric columns**, split into 2–10 quantile bins or at their largest natural gap: `soil_depth_cm`, `sun_hours_july`, `vine_density_per_ha`, `annual_rainfall_mm`, `elevation_m`, `soil_ph`. None gives a full reversal.
- **`soil_depth_cm`** is the main decoy. It also has a clean gap (70 → 110 cm), but treatment wins in both of its groups.

`douro_paradox.py` runs this whole screen.

## 4. Why pooling reverses it

**Most treatment plots (92%) are in the far zone, where success is higher for both methods (about 32% versus 25%). Most control plots (75%) are in the near zone.** Pooling therefore credits the new method with the advantage of its location, even though it does slightly worse than the old method within each zone.
