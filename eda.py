import os

import matplotlib.pyplot as plt
import pandas as pd

from shared import DATA_PATH, FEATURES

os.makedirs("figures", exist_ok=True)
df = pd.read_csv(DATA_PATH)

# Plot 1 - Distribution of popularity
plt.figure(figsize=(8, 5))
plt.hist(df["popularity"], bins=50, edgecolor="black")
plt.xlabel("Popularity")
plt.ylabel("Number of songs")
plt.title("Distribution of Song Popularity")
plt.savefig("figures/popularity_hist.png", dpi=150, bbox_inches="tight")
plt.close()
print(df["popularity"].describe())

print()

# Plot 2 - Correlation heatmap
corr = df[FEATURES + ["popularity"]].corr()
plt.figure(figsize=(10, 8))
plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar(label="Correlation")
plt.xticks(range(len(corr)), corr.columns, rotation=90)
plt.yticks(range(len(corr)), corr.columns)
plt.title("Correlation Between Audio Features and Popularity")
plt.savefig("figures/correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
print(corr["popularity"].sort_values(ascending=False))