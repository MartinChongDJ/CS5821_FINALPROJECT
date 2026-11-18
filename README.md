# Can Audio Features Predict a Song's Popularity?

**CS 5821: Machine Learning — Group Project (Fall 2026)**
Western Michigan University

**Team:** Martin Chong, KoseongWoon
**Group:** The Predictors

---

## Project Overview

This project explores whether a song's audio characteristics — such as danceability, energy, loudness, and tempo — can predict its popularity on Spotify. We apply and compare several machine learning methods covered in CS 5821, from linear regression to tree-based ensembles, and examine how much predictive power comes from the audio itself versus a song's genre.

**Research question:** Is a song's popularity related to its audio features, and which model best captures that relationship?

## Dataset

**Source:** [Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) (Kaggle)

## How to Run
### 1. Set up the environment
```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```