"""
Predict the score of a single match using the separate attack/defense models.

lambda_a = 0.5 * attack_model(team_a features)
         + 0.5 * defense_model(team_b features)

The attack model asks: "how many does this team score?"
The defense model asks: "how many does this defense let in?"
Blending both gives a more complete picture than a single model.
"""

import numpy as np
import pickle
import pandas as pd
from pathlib import Path
from scipy.stats import poisson

PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
ATTACK_PATH   = PROCESSED_DIR / "model_attack.pkl"
DEFENSE_PATH  = PROCESSED_DIR / "model_defense.pkl"
MAX_GOALS     = 8


def _load_attack():
    with open(ATTACK_PATH, "rb") as f:
        return pickle.load(f)


def _load_defense():
    with open(DEFENSE_PATH, "rb") as f:
        return pickle.load(f)


def most_likely_score(lambda_a: float, lambda_b: float) -> tuple:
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
    stats_a / stats_b must contain:
      attack_strength, defense_strength, form, clean_sheet_rate,
      recent_goals_5, h2h_goal_diff, ranking
    """
    attack_model  = _load_attack()
    defense_model = _load_defense()

    def _attack_feats(attacker, defender):
        return pd.DataFrame([{
            "attack_strength": attacker["attack_strength"],
            "form":            attacker["form"],
            "recent_goals_5":  attacker["recent_goals_5"],
            "h2h_goal_diff":   attacker["h2h_goal_diff"],
            "ranking_diff":    attacker["ranking"] - defender["ranking"],
        }])

    def _defense_feats(attacker, defender):
        # Uses the DEFENDER's features — how porous is this defense?
        return pd.DataFrame([{
            "opponent_defense":     defender["defense_strength"],
            "opp_clean_sheet_rate": defender["clean_sheet_rate"],
            "opp_form":             defender["form"],
            "ranking_diff":         attacker["ranking"] - defender["ranking"],
        }])

    # Goals team A scores: blend attack view (team A) + defense view (team B)
    xg_a_attack  = float(attack_model.predict(_attack_feats(stats_a, stats_b))[0])
    xg_a_defense = float(defense_model.predict(_defense_feats(stats_a, stats_b))[0])
    lambda_a     = 0.5 * xg_a_attack + 0.5 * xg_a_defense

    # Goals team B scores: blend attack view (team B) + defense view (team A)
    xg_b_attack  = float(attack_model.predict(_attack_feats(stats_b, stats_a))[0])
    xg_b_defense = float(defense_model.predict(_defense_feats(stats_b, stats_a))[0])
    lambda_b     = 0.5 * xg_b_attack + 0.5 * xg_b_defense

    score_a, score_b = most_likely_score(lambda_a, lambda_b)

    return {
        "team_a":            team_a,
        "team_b":            team_b,
        "expected_goals_a":  round(lambda_a, 2),
        "expected_goals_b":  round(lambda_b, 2),
        "predicted_score_a": score_a,
        "predicted_score_b": score_b,
    }
