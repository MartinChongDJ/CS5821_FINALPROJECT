# Can Audio Features Predict a Song's Popularity?

Western Michigan University\
**CS 5821: Machine Learning — Final Project**

**Team:** Martin Dun Jiu Chong, Seongwoon Ko

> **📄 Final report:** [MartinDunJiu-Chong_Seongwoon-Ko.pdf](report/MartinDunJiu-Chong_Seongwoon-Ko.pdf)
> This README is a guide to the code and how to run it. The full analysis and discussion are in the report.

---

## Project Overview

This project asks whether a song's audio features, such as danceability, energy, loudness and tempo, can predict its popularity on Spotify. We compare models of increasing flexibility, from a null model and linear regression to a pruned decision tree and a random forest, and test how much a song's genre adds beyond its audio features.

**Hypothesis:** audio features are related to popularity, but only weakly, because popularity also depends on factors the audio cannot capture, such as artist fame, marketing and playlist exposure.

## Dataset

**Source:** [Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) (Kaggle)

- **Target:** `popularity`, a 0–100 score based mainly on a track's total plays and how recent they are
- **Predictors:** 14 audio and track features (danceability, energy, key, loudness, mode, speechiness, acousticness, instrumentalness, liveness, valence, tempo, time signature, duration, explicit), plus `track_genre` in selected models

**Cleaning** (`data_cleaning.py`):

| Step | Cleaning action | Rows remaining |
|---|---|---|
| 0 | Raw dataset | 114,000 |
| 1 | Removed index column and 1 row with missing values | 113,999 |
| 2 | Removed invalid time signatures (below 3) | 112,863 |
| 3 | Removed duplicate songs listed under several genres | 88,732 |
| 4 | Removed songs with popularity 0 | 79,398 |

The cleaned data is split 80/20 into a training set (63,518 songs) and a test set (15,880 songs) with a fixed random seed.

## Project Structure

```
CS5821_FINALPROJECT/
├── data/
│   ├── preclean_dataset.csv     # raw Kaggle dataset
│   └── postclean_dataset.csv    # cleaned dataset used by all models
├── figures/                     # all plots used in the report and slides
├── report/                      # final report
│   └── MartinDunJiu-Chong_Seongwoon-Ko.pdf
├── results/                     # model results as CSV files
├── data_cleaning.py             # cleans the raw dataset
├── shared.py                    # shared train/test split, preprocessing and 5-fold CV
├── eda.py                       # exploratory data analysis plots
├── linear.py                    # null model, linear regression, Ridge, Lasso
├── decision_tree.py             # decision tree with cost-complexity pruning
├── random_forest.py             # random forest with and without genre
├── model_comparison.py          # combines all results into one table and chart
├── requirements.txt
└── README.md
```

## Methods

All models use the same 80/20 train/test split and 5-fold cross-validation, defined in `shared.py`, so their results are directly comparable. Features are standardized (and genre one-hot encoded) inside scikit-learn pipelines, so preprocessing is fitted only on training data. The test set is used once, for final evaluation.

| Model | Tuning |
|---|---|
| Null model | Predicts the mean training popularity (baseline) |
| Linear regression | — |
| Ridge, Lasso | α tuned with GridSearchCV (5-fold CV) |
| Decision tree | Cost-complexity pruning, α tuned with 5-fold CV |
| Random forest | RandomizedSearchCV (5-fold CV), with and without genre |

## How to Run

### 1. Set up the environment
```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the scripts in order
Run all commands from the project root folder.
```bash
python data_cleaning.py      # data/preclean_dataset.csv → data/postclean_dataset.csv
python eda.py                # exploratory plots → figures/
python linear.py             # → results/linear.csv
python decision_tree.py      # → results/decision_tree.csv
python random_forest.py      # → results/random_forest.csv
python model_comparison.py   # → results/model_comparison.csv, figures/model_comparison.png
```
`model_comparison.py` must run last, since it reads the other scripts' results.

## Results

| Model | Test RMSE | Test R² |
|---|---|---|
| Null model | 18.24 | 0.000 |
| Linear regression | 17.52 | 0.077 |
| Ridge | 17.52 | 0.077 |
| Lasso | 17.52 | 0.077 |
| Decision tree (pruned) | 17.15 | 0.116 |
| Random forest (audio only) | 16.30 | 0.201 |
| **Random forest (with genre)** | **14.54** | **0.364** |

## Key Findings

- **Audio features predict popularity only weakly.** Linear models explain about 8% of the variance; a random forest explains about 20% from the same audio features, showing the relationships are nonlinear.
- **Instrumentalness is the strongest audio predictor.** It is the last feature Lasso keeps and the top audio feature in the random forest; more instrumental tracks tend to be less popular.
- **Genre adds a lot.** Adding genre raises the random forest's R² from 0.201 to 0.364.
- **Most of popularity remains unexplained,** supporting our hypothesis that factors outside the audio, such as artist fame and marketing, matter more.