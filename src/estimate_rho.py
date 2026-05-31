"""
Estimate the Dixon-Coles rho parameter from historical World Cup match data.

rho captures the negative correlation between the two teams' goals in a match:
when one team scores, the other tends to defend more, making low-score outcomes
(0-0, 1-0, 0-1, 1-1) deviate from what independent Poisson would predict.

We find the rho that maximises the Dixon-Coles log-likelihood over all
group-stage World Cup matches from 2006-2022 using the teams' rolling
attack/defence averages as lambda proxies.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import poisson
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent))
from data_loader import load_results

WINDOW = 10
MIN_MATCHES = 3


def _avg(history, key, window):
    recent = history[-window:]
    if len(recent) < MIN_MATCHES:
        return None
    return float(np.mean([m[key] for m in recent]))


def dc_tau(i, j, lam_a, lam_b, rho):
    """Dixon-Coles correction factor for the four low-score outcomes."""
    if   i == 0 and j == 0: return 1 - lam_a * lam_b * rho
    elif i == 1 and j == 0: return 1 + lam_b * rho
    elif i == 0 and j == 1: return 1 + lam_a * rho
    elif i == 1 and j == 1: return 1 - rho
    else:                   return 1.0


def compute_wc_lambda_pairs(results):
    """
    Replay all competitive matches chronologically. For each World Cup
    group-stage match collect (lambda_home, lambda_away, goals_home, goals_away).
    Lambda is the team's rolling average goals scored.
    """
    history = {}
    pairs = []

    for _, match in results.sort_values("date").iterrows():
        home, away = match["home_team"], match["away_team"]
        gh, ga     = int(match["goals_home"]), int(match["goals_away"])

        hist_h = history.get(home, [])
        hist_a = history.get(away, [])

        lam_h = _avg(hist_h, "goals_scored", WINDOW)
        lam_a = _avg(hist_a, "goals_scored", WINDOW)

        if match["tournament"] == "FIFA World Cup" and lam_h and lam_a:
            pairs.append((lam_h, lam_a, gh, ga))

        pts_h = 3 if gh > ga else (1 if gh == ga else 0)
        pts_a = 3 - pts_h if gh != ga else 1

        for team, gs, gc, pts in [(home, gh, ga, pts_h), (away, ga, gh, pts_a)]:
            history.setdefault(team, []).append({
                "goals_scored": gs, "goals_conceded": gc, "points": pts,
            })

    return pairs


def neg_log_likelihood(rho, pairs):
    """Total negative log-likelihood of the WC data under Dixon-Coles with given rho."""
    total = 0.0
    for lam_h, lam_a, gh, ga in pairs:
        tau = dc_tau(gh, ga, lam_h, lam_a, rho)
        if tau <= 0:
            return 1e9
        ll = (np.log(poisson.pmf(gh, lam_h)) +
              np.log(poisson.pmf(ga, lam_a)) +
              np.log(tau))
        total += ll
    return -total


def estimate_rho():
    print("Loading competitive match results...")
    results = load_results()

    print("Building lambda pairs for World Cup matches...")
    pairs = compute_wc_lambda_pairs(results)
    print(f"  {len(pairs)} World Cup matches with sufficient history")

    print("Optimising rho via MLE...")
    result = minimize_scalar(
        neg_log_likelihood,
        args=(pairs,),
        bounds=(-0.5, 0.5),
        method="bounded",
    )
    rho = result.x
    print(f"\nEstimated rho: {rho:.4f}")
    print("(Typical range for football: -0.05 to -0.20)")
    return rho


if __name__ == "__main__":
    estimate_rho()
