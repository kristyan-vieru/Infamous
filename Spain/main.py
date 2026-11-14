import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

price_guide = pd.read_csv("office_price_guide.csv")
purchases = pd.read_csv("purchases.csv")

purchases["Unit_price"] = purchases["Total_paid_eur"] / purchases["Quantity"]

merged = purchases.merge(price_guide, on="Product", how="left")

valid_purchases = merged[
    (merged["Unit_price"] >= merged["Fair_min_eur"]) &
    (merged["Unit_price"] <= merged["Fair_max_eur"])
]

board_summary = valid_purchases.pivot_table(
    index="List_no",
    columns="Pilot_no",
    values="Receipt_id",
    aggfunc="count",
    fill_value=0,
)

print(board_summary)

plt.figure(figsize=(10, 6))
plt.imshow(board_summary, cmap="Blues", interpolation="nearest")
plt.colorbar(label="Număr achiziții valide")
plt.title("¡Feliz Navidad! - Reconstrucția tablei de Crăciun")
plt.xlabel("Număr Pilot")
plt.ylabel("Număr Suvenir (List_no)")
plt.xticks(range(21), [f"P{i}" for i in range(1, 22)])
plt.yticks(range(6), price_guide["Product"])
plt.savefig("christmas_board.png", bbox_inches="tight")
plt.show()