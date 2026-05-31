# WK-Predictor

A machine learning-based World Cup match predictor built in Python.

## What it does

WK-Predictor uses historical international football match data and team statistics to predict the outcomes of World Cup matches. It trains a classification model on past results and outputs win/draw/loss probabilities for any given fixture.

## Project structure

```
WK-Predictor/
├── data/
│   ├── raw/          # Original, unmodified source data (CSV / JSON)
│   └── processed/    # Cleaned and feature-engineered data ready for modelling
├── src/
│   ├── __init__.py
│   ├── data_loader.py   # Fetch and parse raw match data
│   ├── features.py      # Feature engineering (ELO ratings, form, head-to-head)
│   ├── model.py         # Train and evaluate the prediction model
│   └── predict.py       # Run predictions for upcoming fixtures
├── README.md
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

1. Place raw match data in `data/raw/`.
2. Run the feature pipeline:
   ```bash
   python src/features.py
   ```
3. Train the model:
   ```bash
   python src/model.py
   ```
4. Predict a match:
   ```bash
   python src/predict.py --home "Netherlands" --away "Argentina"
   ```

## Data

The predictor expects historical international match results with at minimum: date, home team, away team, home goals, away goals. A good public source is the [International football results dataset on Kaggle](https://www.kaggle.com/datasets/martj42/international-football-results-from-1872-to-2017).

## Model

The default model is a gradient-boosted classifier (XGBoost) trained on features such as:

- ELO rating difference between the two teams
- Recent form (last 5/10 matches)
- Head-to-head record
- Tournament stage / neutral venue flag
- FIFA ranking difference
