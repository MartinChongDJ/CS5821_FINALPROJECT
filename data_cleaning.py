import pandas as pd

def clean_data():
    """Clean the raw dataset and save it as data/postclean_dataset.csv."""
    df = pd.read_csv("data/preclean_dataset.csv")
    print("Rows before cleaning:\n", len(df))
    genres_before = set(df["track_genre"])
    print("Genres before cleaning:\n", len(genres_before))

    df = df.drop(columns="Unnamed: 0")
    df = df.dropna()
    print("After removing missing values:\n", len(df))

    print()

    print("Genres with time signature 1:")
    print(df[df.time_signature == 1]["track_genre"].value_counts().head(5).to_string())
    print("Genres of removed time signatures:")
    print(df[df.time_signature < 3]["track_genre"].value_counts().head(5).to_string())

    print()

    #Remove invalid readings time_signature below 3, also removes all tempo = 0 songs)
    df = df[df.time_signature >= 3]
    print("After removing invalid time signatures:\n", len(df))

    print()

    #Remove duplicate songs (the same song is listed under several genres)
    df = df.drop_duplicates(subset="track_id", keep="first")
    print("After removing duplicates:\n", len(df))

    print()

    #Remove songs with popularity = 0
    df = df[df.popularity > 0]
    print("After removing popularity 0:\n", len(df))
    print("Genres after cleaning:\n", df["track_genre"].nunique())
    print("Genres lost:\n", genres_before - set(df["track_genre"]))

    assert df.isna().sum().sum() == 0, "missing values remain"
    assert df.track_id.duplicated().sum() == 0, "duplicate songs remain"
    assert (df.popularity > 0).all(), "popularity = 0 songs remain"
    assert "Unnamed: 0" not in df.columns, "index column not dropped"
    assert (df.tempo > 0).all(), "tempo = 0 songs remain"
    print("All cleaning checks passed.")

    print()

    #Save the cleaned dataset (index=False avoids a new "Unnamed: 0" column)
    df.to_csv("data/postclean_dataset.csv", index=False)
    print("Rows after cleaning:\n", len(df))
    return df

if __name__ == "__main__":
    clean_data()