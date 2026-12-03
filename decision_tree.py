import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from shared import load_split, make_preprocessor, make_cv, random_state


def make_tree(alpha):
    return Pipeline([
        ("preprocessor", make_preprocessor()),
        ("regressor", DecisionTreeRegressor(
            min_samples_leaf=5, ccp_alpha=alpha, random_state=random_state
        ))
    ])


def main():
    os.makedirs("figures", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    X_train, X_test, y_train, y_test = load_split()

    # L16: grow a large tree and obtain its pruning path.
    unpruned = make_tree(0.0).fit(X_train, y_train)
    tree_t0 = unpruned.named_steps["regressor"]
    X_scaled = unpruned.named_steps["preprocessor"].transform(X_train)
    path = tree_t0.cost_complexity_pruning_path(X_scaled, y_train)
    positive = np.unique(path.ccp_alphas[path.ccp_alphas > 0])

    # Select a compact log-spaced subset of the pruning path.
    if len(positive):
        targets = np.geomspace(positive[0], positive[-1], 16)
        indices = np.searchsorted(positive, targets).clip(0, len(positive)-1)
        alphas = np.unique(np.r_[0.0, positive[indices]])
    else:
        alphas = np.array([0.0])
    print("Unpruned leaves:", tree_t0.get_n_leaves(), flush=True)
    print("Pruning path candidates:", len(path.ccp_alphas), flush=True)
    print("CV candidates:", len(alphas), flush=True)

    # L14: preprocessing is fitted inside each CV fold.
    cv_mse_scores = []
    for alpha in alphas:
        scores = cross_val_score(make_tree(alpha), X_train, y_train,
                                 cv=make_cv(), scoring="neg_mean_squared_error",
                                 n_jobs=2)
        cv_mse = -scores.mean()
        cv_mse_scores.append(cv_mse)
        print(f"alpha={alpha:.8g}, CV MSE={cv_mse:.3f}", flush=True)

    best_index = np.argmin(cv_mse_scores)
    best_alpha = alphas[best_index]
    best_tree = make_tree(best_alpha).fit(X_train, y_train)
    pred = best_tree.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    r2 = r2_score(y_test, pred)
    regressor = best_tree.named_steps["regressor"]
    print(f"Best alpha: {best_alpha:.8g}")
    print(f"Best CV MSE: {cv_mse_scores[best_index]:.3f}")
    print("Pruned leaves:", regressor.get_n_leaves())
    print("Pruned depth:", regressor.get_depth())
    print(f"Decision Tree Test RMSE: {rmse:.3f}")
    print(f"Decision Tree Test R2: {r2:.3f}")

    pd.DataFrame([{"Model": "Decision Tree (Pruned)", "Test RMSE": rmse,
                   "Test R2": r2, "CV MSE": cv_mse_scores[best_index],
                   "ccp_alpha": best_alpha,
                   "Unpruned leaves": tree_t0.get_n_leaves(),
                   "Pruned leaves": regressor.get_n_leaves(),
                   "Depth": regressor.get_depth()}]).to_csv(
                       "results/decision_tree.csv", index=False)
    pd.DataFrame({"ccp_alpha": alphas, "CV MSE": cv_mse_scores}).to_csv(
        "results/decision_tree_cv.csv", index=False)

    plt.figure(figsize=(8, 5))
    plt.plot(alphas, cv_mse_scores, marker="o")
    plt.axvline(best_alpha, color="red", linestyle="--", label="Best alpha")
    plt.xscale("symlog", linthresh=max(positive[0], 1e-12) if len(positive) else 1e-6)
    plt.xlabel("Cost-complexity parameter (ccp_alpha)")
    plt.ylabel("5-fold CV MSE")
    plt.title("Decision Tree Pruning")
    plt.legend()
    plt.savefig("figures/decision_tree_pruning.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(16, 7))
    names = best_tree.named_steps["preprocessor"].get_feature_names_out()
    plot_tree(regressor, max_depth=2, feature_names=names, filled=True,
              rounded=True, fontsize=8)
    plt.title("Pruned Decision Tree (First Three Levels; Scaled Features)")
    plt.savefig("figures/decision_tree.png", dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
