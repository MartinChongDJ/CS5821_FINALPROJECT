from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    root = Path(__file__).resolve().parent
    results_dir = root / "results"
    figures_dir = root / "figures"
    results_dir.mkdir(exist_ok=True)
    figures_dir.mkdir(exist_ok=True)

    # Person A's reported test scores from linear.py (rounded to 3 decimals).
    # Update these values if Person A changes the data or reruns the models.
    linear_results = pd.DataFrame([
        ["Null Model", 18.240, float("nan")],
        ["Linear Regression", 17.519, 0.077],
        ["Ridge Regression", 17.519, 0.077],
        ["Lasso Regression", 17.519, 0.077],
    ], columns=["Model", "Test RMSE", "Test R2"])

    columns = ["Model", "Test RMSE", "Test R2"]
    tree_results = pd.read_csv(results_dir / "decision_tree.csv")[columns]
    rf_results = pd.read_csv(results_dir / "random_forest.csv")[columns]
    if len(tree_results) != 1 or len(rf_results) != 2:
        raise ValueError("Expected one decision tree and two random forest results.")

    results = pd.concat([linear_results, tree_results, rf_results], ignore_index=True)
    results = results.round(3)
    results.to_csv(results_dir / "model_comparison.csv", index=False)
    print(results.to_string(index=False, na_rep="N/A"))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for ax, metric, label in zip(axes, ["Test RMSE", "Test R2"],
                                ["Test RMSE (lower is better)", "Test R² (higher is better)"]):
        data = results.dropna(subset=[metric])
        bars = ax.barh(data["Model"], data[metric])
        ax.invert_yaxis()
        ax.set_xlabel(label)
        ax.bar_label(bars, fmt="%.3f", padding=3)
        ax.margins(x=0.18)
    fig.suptitle("Spotify Popularity Prediction: Test Performance")
    fig.savefig(figures_dir / "model_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Saved results/model_comparison.csv and figures/model_comparison.png")


if __name__ == "__main__":
    main()
