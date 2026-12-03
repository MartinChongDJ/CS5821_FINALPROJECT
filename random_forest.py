from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline

from shared import FEATURES, load_split, make_cv, make_preprocessor, random_state


PARAM_DIST = {
    "regressor__n_estimators": [50, 80],
    "regressor__max_features": ["sqrt", 0.5],
    "regressor__min_samples_leaf": [2, 5, 10],
    "regressor__max_depth": [12, 20],
}


def fit_forest(X_train, y_train, with_genre, n_iter=6):
    # Use Person A's preprocessing inside each CV fold. Dense output is
    # manageable here and avoids slow sparse tree splitting on genre dummies.
    prep = make_preprocessor(with_genre=with_genre)
    prep.set_params(sparse_threshold=0)
    pipe = Pipeline([
        ("preprocessor", prep),
        ("regressor", RandomForestRegressor(random_state=random_state, n_jobs=-1)),
    ])
    search = RandomizedSearchCV(
        pipe, PARAM_DIST, n_iter=n_iter, cv=make_cv(),
        scoring="neg_mean_squared_error", random_state=random_state,
        refit=True, n_jobs=1, verbose=2, error_score="raise",
    )
    search.fit(X_train, y_train)
    return search


def save_importance(model, suffix):
    names = model.named_steps["preprocessor"].get_feature_names_out()
    values = model.named_steps["regressor"].feature_importances_
    importance = pd.Series(values, index=names).sort_values(ascending=False)
    importance.to_csv(f"results/rf_importance_{suffix}.csv", header=["importance"])
    # Combine dummy columns into one genre feature for a readable comparison.
    grouped = pd.Series({name: importance[f"num__{name}"] for name in FEATURES})
    if suffix == "with_genre":
        grouped["track_genre (combined)"] = importance[importance.index.str.startswith("genre__")].sum()
    grouped = grouped.sort_values()
    plt.figure(figsize=(8, 6))
    plt.barh(grouped.index, grouped.values)
    plt.xlabel("Impurity-based feature importance")
    plt.title(f"Random Forest Feature Importance ({suffix.replace('_', ' ')})")
    plt.tight_layout()
    plt.savefig(f"figures/rf_importance_{suffix}.png", dpi=150)
    plt.close()


def main():
    Path("figures").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    X_train, X_test, y_train, y_test = load_split(with_genre=True)
    rows = []
    for with_genre in [False, True]:
        suffix = "with_genre" if with_genre else "without_genre"
        cols = FEATURES + (["track_genre"] if with_genre else [])
        print(f"\nRandom Forest ({suffix.replace('_', ' ')})", flush=True)
        search = fit_forest(X_train[cols], y_train, with_genre)
        predictions = search.predict(X_test[cols])
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        r2 = r2_score(y_test, predictions)
        print("Best parameters:", search.best_params_, flush=True)
        print(f"Best CV MSE: {-search.best_score_:.3f}")
        print(f"Test RMSE: {rmse:.3f}")
        print(f"Test R2: {r2:.3f}", flush=True)
        rows.append({"Model": f"Random Forest ({suffix.replace('_', ' ')})",
                     "CV MSE": -search.best_score_, "Test RMSE": rmse,
                     "Test R2": r2, "Best Parameters": str(search.best_params_)})
        pd.DataFrame(rows).to_csv("results/random_forest.csv", index=False)
        pd.DataFrame(search.cv_results_).to_csv(f"results/rf_cv_{suffix}.csv", index=False)
        save_importance(search.best_estimator_, suffix)
    results = pd.DataFrame(rows)
    print("\nGenre comparison:")
    print(results[["Model", "Test RMSE", "Test R2"]].to_string(index=False))
    print(f"RMSE reduction with genre: {rows[0]['Test RMSE'] - rows[1]['Test RMSE']:.3f}")


if __name__ == "__main__":
    main()
