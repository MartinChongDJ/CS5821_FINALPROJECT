import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from shared import FEATURES, load_split, make_cv, make_preprocessor

os.makedirs("figures", exist_ok=True)
X_train, X_test, y_train, y_test = load_split()

# Null model - always predict average popularity
null_rmse = np.sqrt(np.mean((y_test - y_train.mean()) ** 2))
print("Null Model Test RMSE:", round(null_rmse, 3))
print()

# Linear regression
linear_pipe = Pipeline([
    ("preprocessor", make_preprocessor()),
    ("regressor", LinearRegression())
])
cv_mse = -cross_val_score(linear_pipe, X_train, y_train, cv=make_cv(),
                          scoring="neg_mean_squared_error").mean()
linear_pipe.fit(X_train, y_train)
linear_pred = linear_pipe.predict(X_test)
print("Linear CV MSE:", round(cv_mse, 3))
print("Linear Test RMSE:", round(np.sqrt(np.mean((y_test - linear_pred) ** 2)), 3))
print("Linear Test R2:", round(linear_pipe.score(X_test, y_test), 3))

# Residual plot
plt.figure(figsize=(7, 5))
plt.scatter(linear_pred, y_test - linear_pred, s=2, alpha=0.1)
plt.axhline(0, color="red")
plt.xlabel("Predicted popularity")
plt.ylabel("Residual")
plt.title("Linear Regression Residuals")
plt.savefig("figures/linear_residuals.png", dpi=150, bbox_inches="tight")
plt.close()
print()

# Ridge regression
ridge_pipe = Pipeline([
    ("preprocessor", make_preprocessor()),
    ("regressor", Ridge())
])
ridge_search = GridSearchCV(ridge_pipe, {"regressor__alpha": np.logspace(-3, 3, 13)},
                            cv=make_cv(), scoring="neg_mean_squared_error")
ridge_search.fit(X_train, y_train)
ridge_pred = ridge_search.predict(X_test)
print("Ridge best alpha:", ridge_search.best_params_["regressor__alpha"])
print("Ridge CV MSE:", round(-ridge_search.best_score_, 3))
print("Ridge Test RMSE:", round(np.sqrt(np.mean((y_test - ridge_pred) ** 2)), 3))
print("Ridge Test R2:", round(ridge_search.best_estimator_.score(X_test, y_test), 3))
print()

# Lasso regression
lasso_pipe = Pipeline([
    ("preprocessor", make_preprocessor()),
    ("regressor", Lasso(max_iter=5000))
])
lasso_search = GridSearchCV(lasso_pipe, {"regressor__alpha": np.logspace(-3, 0, 10)},
                            cv=make_cv(), scoring="neg_mean_squared_error")
lasso_search.fit(X_train, y_train)
lasso_pred = lasso_search.predict(X_test)
print("Lasso best alpha:", lasso_search.best_params_["regressor__alpha"])
print("Lasso CV MSE:", round(-lasso_search.best_score_, 3))
print("Lasso Test RMSE:", round(np.sqrt(np.mean((y_test - lasso_pred) ** 2)), 3))
print("Lasso Test R2:", round(lasso_search.best_estimator_.score(X_test, y_test), 3))

coefs = pd.Series(lasso_search.best_estimator_.named_steps["regressor"].coef_, index=FEATURES).sort_values()
print(coefs.round(3).to_string())
print()

plt.figure(figsize=(8, 6))
plt.barh(coefs.index, coefs.values)
plt.axvline(0, color="black")
plt.xlabel("Coefficient")
plt.title("Lasso Coefficients")
plt.savefig("figures/lasso_coefficients.png", dpi=150, bbox_inches="tight")
plt.close()

for alpha in [0.01, 0.1, 0.5, 1, 2]:
    lasso_model = Pipeline([
        ("preprocessor", make_preprocessor()),
        ("regressor", Lasso(alpha=alpha, max_iter=5000))
    ])
    lasso_model.fit(X_train, y_train)
    c = pd.Series(lasso_model.named_steps["regressor"].coef_, index=FEATURES)
    print(f"alpha={alpha}: kept {(c != 0).sum()} features, dropped {list(c[c == 0].index)}")

# Save results for model comparison
os.makedirs("results", exist_ok=True)
pd.DataFrame({
    "Model": ["Null Model", "Linear Regression", "Ridge Regression", "Lasso Regression"],
    "Test RMSE": [null_rmse,
                  np.sqrt(np.mean((y_test - linear_pred) ** 2)),
                  np.sqrt(np.mean((y_test - ridge_pred) ** 2)),
                  np.sqrt(np.mean((y_test - lasso_pred) ** 2))],
    "Test R2": [0.0,
                linear_pipe.score(X_test, y_test),
                ridge_search.best_estimator_.score(X_test, y_test),
                lasso_search.best_estimator_.score(X_test, y_test)],
}).to_csv("results/linear.csv", index=False)