import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

random_state = 99
DATA_PATH = "data/postclean_dataset.csv"
FEATURES = ["danceability", "energy", "key", "loudness", "mode", "speechiness",
         "acousticness", "instrumentalness", "liveness", "valence", "tempo",
         "time_signature", "duration_ms", "explicit"]


def load_split(with_genre=False):
    df = pd.read_csv(DATA_PATH)
    X = df[FEATURES + (["track_genre"] if with_genre else [])]
    y = df["popularity"]
    return train_test_split(X, y, test_size=0.2, random_state=random_state)


def make_preprocessor(with_genre=False):
    steps = [("num", StandardScaler(), FEATURES)]
    if with_genre:
        steps.append(("genre", OneHotEncoder(handle_unknown="ignore"), ["track_genre"]))
    return ColumnTransformer(steps)


def make_cv(folds=5):
    return KFold(n_splits=folds, shuffle=True, random_state=random_state)


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_split()
    print("Train:", X_train.shape, "Test:", X_test.shape)
    print(X_train.head())

    print()

    Xg_train, Xg_test, yg_train, yg_test = load_split(with_genre=True)
    print("With genre:", Xg_train.shape)

    prep = make_preprocessor()
    print("Scaled:", prep.fit_transform(X_train).shape)

    print("Folds:", make_cv().get_n_splits())