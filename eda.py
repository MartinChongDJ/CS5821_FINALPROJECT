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
print(df["popularity"].describe().to_string())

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
print(corr["popularity"].sort_values(ascending=False).to_string())

print("Energy vs loudness:", round(corr.loc["energy", "loudness"], 2))
print("Energy vs acousticness:", round(corr.loc["energy", "acousticness"], 2))

# Plot 3 - Average popularity by genre
genre_pop = df.groupby("track_genre")["popularity"].mean().sort_values()
top_bottom = pd.concat([genre_pop.head(10), genre_pop.tail(10)])
plt.figure(figsize=(8, 7))
plt.barh(top_bottom.index, top_bottom.values)
plt.xlabel("Average popularity")
plt.title("10 Least and 10 Most Popular Genres")
plt.savefig("figures/popularity_by_genre.png", dpi=150, bbox_inches="tight")
plt.close()

print()
print("Least popular genres:\n", genre_pop.head(3).round(1).to_string())
print()
print("Most popular genres:\n", genre_pop.tail(3).round(1).to_string())
print()

# Plot 4 - Selected audio features vs. popularity
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
for ax, col in zip(axes.flat, ["instrumentalness",
                               "speechiness",
                               "danceability",
                               "loudness"]):
    ax.scatter(df[col], df["popularity"], s=2, alpha=0.1)
    ax.set_xlabel(col)
    ax.set_ylabel("popularity")
plt.suptitle("Audio Features vs. Popularity")
plt.tight_layout()
plt.savefig("figures/features_vs_popularity.png", dpi=150, bbox_inches="tight")
plt.close()

print()

# Numbers for report
print("Songs with instrumentalness < 0.01:",
      round((df["instrumentalness"] < 0.01).mean(), 3))
print("Songs with speechiness > 0.8:", (df["speechiness"] > 0.8).sum())