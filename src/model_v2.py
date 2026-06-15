"""
Train separate attack and defense XGBoost models.

Attack model  — predicts goals scored using the attacker's own features.
Defense model — predicts goals scored using the defender's features.

At prediction time (predict_v2.py) the two outputs are blended 50/50.

Saved to:
  data/processed/model_attack.pkl
  data/processed/model_defense.pkl
"""

import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from xgboost import XGBRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

PROCESSED_DIR   = Path(__file__).parent.parent / "data" / "processed"
ATTACK_PATH     = PROCESSED_DIR / "model_attack.pkl"
DEFENSE_PATH    = PROCESSED_DIR / "model_defense.pkl"

# Features the attack model sees — all about the team that is scoring
ATTACK_FEATURES = [
    "attack_strength",
    "form",
    "recent_goals_5",
    "h2h_goal_diff",
    "ranking_diff",
]

# Features the defense model sees — all about the team that is conceding
# (opp_clean_sheet_rate and opp_form are the DEFENDER's own clean-sheet rate
#  and form, added to features.csv in features.py)
DEFENSE_FEATURES = [
    "opponent_defense",
    "opp_clean_sheet_rate",
    "opp_form",
    "ranking_diff",
]

TARGET = "goals_scored"


def load_features() -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DIR / "features.csv")


def _build_pipeline() -> Pipeline:
    return Pipeline([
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


def _train_one(df, features, label):
    X       = df[features]
    y       = df[TARGET]
    weights = np.where(df["is_competitive"] == 1, 3.0, 1.0)

    X_train, X_test, y_train, y_test, w_train, _ = train_test_split(
        X, y, weights, test_size=0.2, random_state=42
    )

    pipeline = _build_pipeline()
    pipeline.fit(X_train, y_train, model__sample_weight=w_train)

    preds    = pipeline.predict(X_test)
    mae      = mean_absolute_error(y_test, preds)
    baseline = mean_absolute_error(y_test, [y_train.mean()] * len(y_test))
    print(f"  {label} MAE: {mae:.3f} goals  (baseline {baseline:.3f})")

    return pipeline


def train():
    df = load_features()
    print(f"Loaded {len(df)} rows from features.csv\n")

    print("Training attack model...")
    attack_model = _train_one(df, ATTACK_FEATURES, "Attack")

    print("Training defense model...")
    defense_model = _train_one(df, DEFENSE_FEATURES, "Defense")

    with open(ATTACK_PATH, "wb") as f:
        pickle.dump(attack_model, f)
    print(f"\nAttack model  saved -> {ATTACK_PATH}")

    with open(DEFENSE_PATH, "wb") as f:
        pickle.dump(defense_model, f)
    print(f"Defense model saved -> {DEFENSE_PATH}")

    return attack_model, defense_model


if __name__ == "__main__":
    train()
