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
print("Test RMSE:", round(null_rmse, 3))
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
print()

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