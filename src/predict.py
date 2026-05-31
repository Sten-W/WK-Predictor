"""Predict the score of a single match given precomputed team stats."""

import numpy as np
import pickle
import pandas as pd
from pathlib import Path
from scipy.stats import poisson

MODEL_PATH = Path(__file__).parent.parent / "data" / "processed" / "model.pkl"
MAX_GOALS  = 8


def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def most_likely_score(lambda_a: float, lambda_b: float) -> tuple:
    """
    Return the single most probable scoreline given expected goals for each team.
    Uses the joint Poisson probability grid — the cell (i, j) with the highest
    probability becomes the predicted score.
    """
    probs = np.outer(
        poisson.pmf(range(MAX_GOALS + 1), lambda_a),
        poisson.pmf(range(MAX_GOALS + 1), lambda_b),
    )
    idx = np.unravel_index(np.argmax(probs), probs.shape)
    return int(idx[0]), int(idx[1])


def predict_match(
    team_a:  str,
    team_b:  str,
    stats_a: dict,
    stats_b: dict,
) -> dict:
    """
    Predict the score of a match between team_a and team_b.

    stats_a / stats_b must contain:
      attack_strength, defense_strength, form, clean_sheet_rate,
      recent_goals_5, h2h_goal_diff, ranking
    """
    model = load_model()

    def _features(attacker, defender):
        return pd.DataFrame([{
            "attack_strength":  attacker["attack_strength"],
            "opponent_defense": defender["defense_strength"],
            "form":             attacker["form"],
            "clean_sheet_rate": attacker["clean_sheet_rate"],
            "recent_goals_5":   attacker["recent_goals_5"],
            "h2h_goal_diff":    attacker["h2h_goal_diff"],
            "ranking_diff":     attacker["ranking"] - defender["ranking"],
        }])

    lambda_a = float(model.predict(_features(stats_a, stats_b))[0])
    lambda_b = float(model.predict(_features(stats_b, stats_a))[0])

    score_a, score_b = most_likely_score(lambda_a, lambda_b)

    return {
        "team_a":            team_a,
        "team_b":            team_b,
        "expected_goals_a":  round(lambda_a, 2),
        "expected_goals_b":  round(lambda_b, 2),
        "predicted_score_a": score_a,
        "predicted_score_b": score_b,
    }
