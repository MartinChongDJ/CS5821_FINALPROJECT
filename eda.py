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