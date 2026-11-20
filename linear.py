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

