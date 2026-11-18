import pandas as pd

def clean_data():
    """Clean the raw dataset and save it as data/postclean_dataset.csv."""
    df = pd.read_csv("data/preclean_dataset.csv")
    print("Rows before cleaning:", len(df))

    df = df.drop(columns="Unnamed: 0")
    df = df.dropna()

    #Remove invalid readings (time_signature = 0 also removes all tempo = 0 songs)
    df = df[df.time_signature > 0]

    #Remove duplicate songs (the same song is listed under several genres)
    df = df.drop_duplicates(subset="track_id", keep="first")

    #Remove songs with popularity = 0
    df = df[df.popularity > 0]

    #Save the cleaned dataset (index=False avoids a new "Unnamed: 0" column)
    df.to_csv("data/postclean_dataset.csv", index=False)
    print("Rows after cleaning:", len(df))
    return df

if __name__ == "__main__":
    clean_data()