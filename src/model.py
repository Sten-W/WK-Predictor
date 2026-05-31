"""Train an XGBoost Poisson model and save it to disk."""

import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from xgboost import XGBRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
MODEL_PATH    = PROCESSED_DIR / "model.pkl"

FEATURES = [
    "attack_strength",
    "opponent_defense",
    "form",
    "clean_sheet_rate",
    "recent_goals_5",
    "h2h_goal_diff",
    "ranking_diff",
]
TARGET = "goals_scored"

# Why XGBoost instead of PoissonRegressor?
# The linear Poisson model can only learn straight-line relationships between
# each feature and expected goals. XGBoost uses decision trees, so it can learn
# threshold effects — e.g. "if ranking_diff > 400 AND form is poor, xG drops sharply".
# This produces a wider spread of predicted xG values, which gives more variety
# in the final scoreline predictions.
#
# objective='count:poisson' tells XGBoost to use the same Poisson loss function
# as before, so the outputs are still interpreted as expected goal counts (>= 0).


def load_features() -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DIR / "features.csv")


def build_pipeline() -> Pipeline:
    return Pipeline([
        # Fill any remaining NaN values with the column median before XGBoost sees them
        ("imputer", SimpleImputer(strategy="median")),
        ("model", XGBRegressor(
            objective        = "count:poisson",
            n_estimators     = 500,
            max_depth        = 4,
            learning_rate    = 0.03,
            subsample        = 0.8,
            colsample_bytree = 0.8,
            min_child_weight = 5,
            random_state     = 42,
            verbosity        = 0,
        )),
    ])


def train():
    df = load_features()
    X  = df[FEATURES]
    y  = df[TARGET]

    # Competitive matches (qualifiers, tournaments) weighted 3× over friendlies
    weights = np.where(df["is_competitive"] == 1, 3.0, 1.0)

    X_train, X_test, y_train, y_test, w_train, _ = train_test_split(
        X, y, weights, test_size=0.2, random_state=42
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train, model__sample_weight=w_train)

    preds    = pipeline.predict(X_test)
    mae      = mean_absolute_error(y_test, preds)
    baseline = mean_absolute_error(y_test, [y_train.mean()] * len(y_test))
    print(f"Model MAE:    {mae:.3f} goals")
    print(f"Baseline MAE: {baseline:.3f} goals  (always predict the mean)")

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(pipeline, f)
    print(f"Model saved to {MODEL_PATH}")
    return pipeline


if __name__ == "__main__":
    train()
